# Changelog

All notable changes to SpaceCore are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.6.2] — 2026-12-28

### Fixed

- `resolve_context_priority(None, x)` returns the context of the space that owns the element
  `x`. In 0.6.0 and 0.6.1 an element carried no context of its own, so the call fell back to
  the ambient default: an element of a `float32` space resolved to the default `float64`
  context. A context passed explicitly still takes priority.
- `NumpyOps.assparse` accepts a sparse matrix held by JAX or Torch and returns SciPy storage
  with the same entries, in the requested format and dtype. Before, the matrix went to array
  conversion and raised. `SparseLinOp.convert` to a NumPy context goes through the same call,
  so it failed the same way. No dense array is formed, and repeated Torch COO entries are
  summed.

### Added

- `Element.ctx`, a read-only property that returns the context of the element's space.

## [0.6.1] — 2026-12-28

### Fixed

- A `MatrixFreeLinOp` built from a coordinate adjoint, with `euclidean_adjoint=True` or
  `from_coordinate_adjoint`, keeps the callbacks as supplied and applies the Riesz maps of its
  current endpoints on every call. 0.6.0 wrapped the adjoint once, around the spaces the
  operator was built with. After `convert` to another backend, `rapply` on a non-Euclidean
  space then raised `TypeError`, because the weights of the old backend met an array of the
  new one.
- Rebuilding a `MatrixFreeLinOp`, by `convert` or a pytree round trip, no longer repeats the
  construction warning about a metric adjoint on a non-Euclidean space.

### Added

- One adjoint policy for every `LinOp`. A subclass implements `_rapply_core`, the adjoint in
  the declared inner products, or `_euclidean_rapply_core`, the coordinate adjoint, and the
  operator applies the Riesz maps. Batches have the same choice between `_rvapply_core` and
  `_euclidean_rvapply_core`; without a batch hook the scalar adjoint is vectorized. A class
  that defines both forms of one action raises `TypeError` when it is created.
- `MatrixFreeLinOp` takes `euclidean_rapply=` and `euclidean_rvapply=`. Pass `None` in the
  `rapply` position: `MatrixFreeLinOp(apply, None, X, Y, euclidean_rapply=reverse)`. Giving
  both `rapply` and `euclidean_rapply` raises `TypeError`. Existing calls with
  `euclidean_adjoint=True` work unchanged.
- A forward-only operator: `MatrixFreeLinOp(apply, None, X, Y)`. Its `rapply` raises
  `NotImplementedError`.

## [0.6.0] — 2026-12-28

### Migration

- Public methods take and return elements. `X.add(x, y)`, `A.apply(x)`, `F.grad(x)`,
  `F.prox(x, step)` and every solver take `Element` arguments and return `Element`
  results. Build an element with `X.element(data)`, read the data with `x.value`. A raw
  array passed to a public method raises `SpaceValidationError` when checks are on.
  Scalars (`inner`, `norm`, `value`), coordinates (`flatten`) and covectors (`riesz`)
  stay backend values, and so do members of `RealField`.
- With checks enabled, `X.element(data)` checks membership and public methods
  check input ownership. Methods that guarantee closure can skip output checks.
  `scale` and `axpy` reject vector multipliers and results of the wrong dtype.
- `DenseElement`, `LowRankElement` and `TreeElement` are removed. `Element(space, payload)`
  is the only element class. A plain tree is no longer accepted where a `TreeElement` was.
- Build a factored Hermitian member with `H.element((U, d))`. The columns of `U`
  have the space dtype and the weights `d` have its corresponding real dtype.
  Operator cores receive the stored `Factors(U, d)` from `x.payload`.
  Replace `x.densify()` with `H.densify(x)`. Without that step, `H.flatten`,
  spectral operations and Jordan products raise `CapabilityError`. Adding a
  dense member gives a dense result. Pairing wide factors can use dense temporaries.
- A batch belongs to a stack. `A.vapply`, `F.vvalue`, `F.vgrad`, `X.add_batch` and the
  other batched methods take an element of `X.stacked(N)`, with one leading axis.
  `riesz` and `riesz_inverse` no longer take batches; call them on the stack.
- A space subclass implements `_zeros_core`; `zeros()` returns an element.
- Solver results hold elements: `sc.cg(A, b).x` is an element of `A.domain`.
- `ones()` and `unit()` return elements. A space subclass implements `_ones_core` and
  `_unit_core`, as it implements `_zeros_core`. `psd_proj` returns an element.
- `TreeSpace(structure)` takes the leaf spaces in the structure the elements have:
  `TreeSpace({"point": X, "weight": S})`. The two-argument form is
  `TreeSpace.from_template(template, leaf_spaces)`.
- `T.convert_element(x, ctx)` takes and returns an element.
- Subclasses implement cores, never public methods. A class that defines a public
  checked method such as `value`, `grad`, `apply`, `flatten` or `project` raises
  `TypeError` at class creation, naming the core to implement (`_value_core`, ...).
  0.5.1 accepted such overrides, but batching, sums, scaling and composition called
  the inherited core and skipped them, so the same functional returned different
  values on different paths, and an override calling `self._value_core` recursed.
  Rename the method to its core; call `super()._value_core(x)` to extend a parent.
- Objects pickled with 0.5.1 that contain a scaled operator or functional (for example
  `b * F`, `b - F` or `(b * F) + 1`) fail in this version when evaluated, with an
  `AttributeError` naming `_child`. Rebuild them from their coefficients instead of
  unpickling. Plain shifts such as `F + b` and `F - b` load correctly.
- An array weight is now a live scaling, not a constant: `ctx.asarray(0.) * A` has the
  Hermiticity of `A`, so `LinOpQuadraticForm` rejects it for a non-Hermitian `A`. Use the
  number `0`, or `ZeroLinOp`, for a constant zero.

### Added

- `Space.element(data)`, the checked element factory, on every space.
- `SpaceTree`: every space holds the tree of its leaf spaces, and an atomic space is a
  tree with one leaf.
- `HermitianSpace.densify` and `Factors`.
- `Space.convert_element(x, ctx)` on every space. A factored member stays factored, also
  as a leaf of a tree.

### Fixed

- An operator compares equal to itself without comparing arrays, so `torch.compile` traces a
  Gram operator such as `A.H @ A`, which compared its shared operand with `aten.allclose`.
- A `TreeSpace` whose leaf is itself a tree supports spectral decomposition, spectra and
  reconstruction: a child tree keeps its structured eigenvalues and frames, and only the
  flat `spectrum` view collapses stacked axes. It raised `TypeError` before.
- `TorchOps.kron` accepts a transposed (non-contiguous) factor; Torch's native product
  failed for a transposed factor paired with an identity, as in a complex adjoint view.
- `TorchOps.maximum` and `minimum` accept a Python scalar for either argument, as the
  other backends do; Torch rejected `ops.maximum(tensor, 0.0)`. The scalar keeps the
  tensor's device and floating dtype.
- A `TreeSpace` built from an insertion-ordered optree spec keeps its leaf order when
  compiled. Under `torch.compile` 0.5.1 returned the leaves in sorted key order, so
  `unflatten` put values under the wrong keys; under `jax.jit` it raised a structure
  mismatch, because JAX rebuilds dicts in sorted key order. Dicts now match the spec by key.
- Two `TreeSpace` layouts with the same keys but a different leaf order no longer compare equal.
- Operators read their coefficients live. `DenseLinOp`, `DiagonalLinOp` and `SparseLinOp`
  (SciPy and JAX) no longer keep transposed, conjugated, weighted or reshaped copies made
  at construction. In 0.5.1 an in-place coefficient update, for example an optimizer step,
  or a pickle round trip could leave the adjoint, `to_matrix`, `A` or the Hermiticity
  verdict on the old values. A Torch operator whose coefficients require grad could also
  fail a second independent backward pass.
- Scaling an operator or functional and shifting a functional keep tensor coefficients
  live. `w * (3 * f)`, `3 * (w * A)`, `f + w` and `f - w` no longer multiply or negate
  tensor coefficients at construction, so in-place updates are seen and repeated
  gradients work; a zero trainable offset keeps its gradient. Only Python numbers are folded.
- A 0-D NumPy array on the left of `*`, `+`, `-` or in `np.multiply` stays live. NumPy
  used to turn it into a Python number before SpaceCore saw it, freezing its value.

## [0.5.1] — 2026-12-11

### Migration

- Pass the context as `HermitianSpace(n, ctx)`. Supply tolerances by keyword, for example
  `HermitianSpace(n, ctx, atol=1e-7, rtol=1e-6)`.
- Each `stacked` call adds a leading axis. For a coordinate space `X` the shape of
  `X.stacked(m).stacked(k)` is `(k, m) + X.shape`. Use `X.stacked(m * k)` for a single flat axis.
- For `A: X → Y`, pass one element of `X.stacked(k)` to `A.vapply` and one element of
  `Y.stacked(k)` to `A.rvapply`. This applies to every vector space on which the corresponding
  action is defined. Stack dense starts as rows and native or tree starts along the first axis
  of each array leaf. LOBPCG uses this same layout for `X0` and for `result.x`.

### Added

- `lobpcg(A, X0, *, largest=False, preconditioner=None, max_iter=100, tol=1e-6)`: the k smallest or
  largest eigenpairs of a Hermitian operator by LOBPCG, on any space and metric, eager or compiled
  (`jax.jit`, `torch.compile(fullgraph=True)`).

### Fixed

- `HermitianSpace` accepts a `LowRankElement` in membership checks, `inner`, `norm` and `trace`
  (and therefore in `SquaredL2NormFunctional`). Narrow factors use a small QR reduction for the
  pairing and a weighted Gram expression for differentiation. Signed and repeated columns retain
  their forward accuracy and first derivatives. Trace and mixed dense pairings weight each column
  before contracting, which avoids overflow for rescaled representations of a finite matrix.
  Call `densify()` for operations that require dense members.

- `TorchOps.index_add` accumulates repeated indices, as the base contract and NumPy's `add.at` do; it
  kept one term per repeat, so a graph incidence adjoint was wrong. `TorchOps.take` accepts int32
  indices without an axis.
- `power_iteration`'s default start is generic, so it no longer lies in the kernel of a
  Laplacian-like operator; `HermitianSpace` defaults its tolerances to the square root of machine
  epsilon, so computed products such as `K R K^H` are members.
- `torch.compile` handles functionals on dict-structured tree spaces and native-element operands
  of `cond`.

- CG now handles small positive curvature and small right-hand sides or preconditioners
  without stopping solely because of their scale.
- Power iteration preserves a unit vector when the operator maps it to zero, rejects
  a zero start eagerly, and reports the starting Rayleigh quotient and residual when
  the iteration budget is zero.
- Torch now supports complex Lanczos Ritz vectors, complex-time exponential actions
  on complex Hermitian operators, and Hermitian PSD projection.
- Checked low-rank elements validate the backend, shape and field of their factors
  at construction.
- Proximal operators now honor the configured tracing check level for dynamic steps.

- Dense fusion preserves intermediate Hermitian projections. Materialization probes
  imaginary directions and detects real-linear actions without a complex matrix representation.
- Hermitian Lanczos uses real coefficients, and Lanczos and exponential action recognize
  exact breakdown at zero tolerance. Self-adjointness checks account for coordinate
  projections and the scale of the operator.
- Space and mapping equality distinguish numerically different coefficients used in
  compiled functions. Element application checks the operator's domain geometry.
- Stacks preserve their base scalar field, membership constraints and coordinate
  projection. Coordinate L1 proximal steps respect per-copy and per-leaf weights.
- Block and batched zero maps preserve nested product endpoints. Eager vectorization
  preserves tree layouts and checks the mapped axis length on every input.
- Coordinate p-norm values and gradients rescale finite inputs before raising them to powers.
- Rule lookup for `+`, `*`, `@` and `prox` picks the rule most specific on both operands;
  two incomparable candidates raise `TypeError` instead of the left operand winning.
- Scaling a low-rank element by a real scalar with a complex dtype keeps its weights real.
- `cg` solves for a correction scaled by the largest coordinate of the initial residual, so
  right-hand sides near the underflow or overflow limits and warm starts stay finite.
- `expm_multiply` stops on and reports its indicator for `t A`, so it no longer depends on
  how the time is split between `t` and `A`.
- All five solvers reject negative or non-finite tolerances, non-integer iteration counts and,
  from `standard` checks on eager coordinate spaces, NaN or infinite data.
- The solver tests cover NumPy, JAX JIT and Torch full graphs on dense, weighted, complex,
  Hermitian, tree and native-element inputs. Torch uses its native `while_loop` and `cond`.
- LOBPCG recomputes operator images for the updated Ritz vectors and search directions.
  Its residuals refer to the returned vectors, including for clustered eigenvalues.
- Tree and native batches preserve container structure, including zero-copy blocks. Checked
  block operators reject inconsistent copy counts. Rectangular block actions and adjoints
  return bound trees in the corresponding output stack.
- Composed losses forward auxiliary arguments. Matrix-free functional batches validate one
  scalar per input, and traced scaling handles runtime weights in values, gradients and proxes.
  Small conjugate-proximal steps avoid cancellation.
- JAX distinguishes nested validation policies on SpaceCore arguments when traced checks are
  enabled. Tree-space serialization preserves structure and equality. Torch-backed spaces can
  be pickled after the first use of the array namespace.
- A Torch `SparseLinOp` constructed before compilation supports forward, adjoint and batched
  application in a full graph. The original sparse matrix remains available via `to_sparse()`.
- The MaxCut tutorial checks its corrected dual certificate. The solver documentation and
  executable examples state the residual and iteration conventions.
- CuPy: `assparse` accepts SciPy sparse input; it is copied to the device as a
  `cupyx.scipy.sparse` matrix instead of failing in `cupy.asarray`.
- CuPy: `vectorize(..., excluded=...)` uses the portable loop, since
  `cupy.vectorize` does not support `excluded`.

### Known limitations

- With Torch older than 2.14, `torch.compile(fullgraph=True)` rejects the syntax `A @ x` when both
  operands are SpaceCore objects (Dynamo has no rule for the builtin `@` between user-defined
  objects). Use `A.apply(x)` for a raw member or `A.__matmul__(e)` for a bound element; both compile.

## [0.5.0] — 2026-10-17

SpaceCore is now a toolbox for first-order optimization: spaces with geometry,
operators, functionals and proxes. You extend it by writing check-free *cores*, and
every public method checks its inputs and then calls them. Optimizer adapters and the
functional catalogue moved to the separate
[`spacecore-optimize`](https://github.com/Pavlo3P/spacecore-optimize) package, and
several internal layers were removed.

### Upgrading from 0.4.3 (breaking changes)

**Writing your own spaces, operators and functionals**

- Implement the cores, not the public methods: `_add_core`, `_scale_core` and
  `_inner_core` for a space, `_apply_core` and `_rapply_core` for an operator,
  `_value_core` and `_grad_core` for a functional, and likewise for the other
  operations (`_flatten_core`, `_star_core`, the Jordan cores, ...). The public
  `add`, `apply`, `value`, `grad`, ... run the checks and then call your core.
  Overriding a public method still works: it becomes your class's core.
- A custom `InnerProduct` must supply its Riesz maps, and they must broadcast over
  leading batch axes. A missing map raises `CapabilityError`; only
  `EuclideanInnerProduct` provides identity maps by default.
- Classes declare their constructor fields once (`_fields`, with `_dynamic` naming
  the pytree children). Pytree flattening, `convert` and `==` are derived from that
  declaration, so the pytree `aux` of these classes changed shape, and coordinate
  functionals now compare by their fields instead of by identity.

**Behaviour**

- Functionals are strictly real-valued. Their codomain is always `RealField`, even
  on complex domains, and the `cod` and `real_linear` arguments and the functional
  `scalar_field` property are gone. With checks on, complex outputs, coefficients
  and offsets raise `TypeError`.
- Real spaces reject a non-real multiplier in `scale`, `axpy` and `scale_batch`
  (`SpaceValidationError`); before, only `HermitianSpace` did.
- Spaces reject integer and Boolean dtypes, and complex coefficients over real
  storage, at construction. Use a floating dtype.
- Every linalg solver returns one `LinalgResult(x, converged, num_iters,
  residual_norm, eigenvalue=None, normal_residual_norm=None)`. Renamed fields:
  `eigenvector` and `result` → `x`, `krylov_dim` → `num_iters`, `residual_estimate`
  → `residual_norm`.
- `lanczos_smallest` with a zero initial element raises; under JAX tracing it
  returns a NaN eigenvalue and `converged=False`.
- A one-column or one-row `BlockMatrixLinOp` has a plain space as that endpoint,
  not a one-leaf `TreeSpace`.

**Moved to `spacecore-optimize`** (`import spacecore_optimize as spo`)

- `minimize_scipy`, `line_search_scipy`, `minimize_optax`, `OptaxResult` (and the
  `optax` install extra).
- `least_squares`, `NegativeEntropyFunctional`, `KLDivergenceFunctional`,
  `HuberFunctional`, `SpectralFunctional`, `spectralize`, `eigenvalue_space`,
  `NuclearNormFunctional`, `generalized_shrinkage`, `prox_l1`, `prox_l2sq`,
  `project_nonneg`, `RealifiedFunctional`, `realify`. SpaceCore keeps
  `SquaredL2NormFunctional`, `LpNormFunctional` and `L1NormFunctional`.

**Removed**

| Removed | Use instead |
|---|---|
| `StackedLinOp`, `SumToSingleLinOp` | `BlockMatrixLinOp.stack((A1, A2))`, `BlockMatrixLinOp.from_operators((A1, A2))` |
| `BlockDiagonalLinOp(dom, cod, parts, ctx)` | `BlockDiagonalLinOp(blocks, ctx)` |
| `ShiftedFunctional` | `F + c` |
| `spacecore.opfamily`; `Functional * LinOp` now raises `TypeError` | `F(x) * A` for a frozen value |
| `enable_checks=True/False` | `check_level="standard"/"none"` |
| `checked_method(arg_pos=...)` | `arg_positions=` |
| `enforce_convert_policy` | `obj.convert(ctx)` |
| entry-point backend discovery (`discover_entry_point_ops`) | `register_ops` |
| `power_iteration(check_every=...)` | nothing; it was ignored |
| the `spacecore.kernels` package and its dispatch API (`set_dispatch_mode`, `KernelSpec`, ...) | nothing; it was off by default and slower |
| `BackendOps.free_memory_bytes` and the `psutil` dependency | — |
| the `examples` install extra; notebooks, examples and benchmarks in the repository | the rendered tutorials in the docs |

### Added

- `Element`, a checked member of a space with arithmetic that stays in the space:
  `DenseElement`, and the low-rank Hermitian `LowRankElement`. `A @ x` applies an
  operator to an element.
- `Mapping`, the common parent of `LinOp` and `Functional`; `F @ A` composes a
  functional with an operator, and `A + 0` returns `A`.
- Proximal operators: `Functional.prox` and `conjugate_prox`, with rules for the
  squared norm, the L1 norm in diagonal geometry and indicators. `Set`,
  `NonnegativeOrthant` and `IndicatorFunctional` connect membership, metric
  projection and indicator values. Unsupported cases raise `CapabilityError`.
- `OperatorInnerProduct(M, M_inverse=None)`: a metric given by a self-adjoint
  positive-definite operator. CG in such a space is preconditioned CG.
- `cg(..., preconditioner=K)`.
- Covectors: `CoordinateSpace.pair` / `vpair`, `Functional.differential`,
  `InnerProductSpace.dual_norm`, and `InnerProductSpace.real_inner`.
- `set_traced_check_level` / `get_traced_check_level`: under `jax.jit`, `jax.vmap`
  or `torch.compile`, checks run at most at this level (default `"none"`), so objects
  built at any check level compile.
- Spaces, operators and functionals are hashable, consistently with `==`, and render
  in notebooks (`_repr_html_`).
- `RealField` (the scalar space of functional values) and `CapabilityError` are
  exported.
- Type information: native result types for NumPy, JAX and Torch, and a `py.typed`
  marker in the wheel.

### Changed

- Checks follow the check level throughout. `WeightedInnerProduct` reads its weights
  only from `"standard"` upward, so traced weights work under `jit`; weights may be
  any shape that broadcasts to the space, and equal weightings compare equal. Solvers
  probe self-adjointness only from `"standard"` upward.
- New `"standard"` checks: `unflatten` checks its output, `riesz`, `riesz_inverse`
  and `norm` check their input, and `star` and the Jordan operations check inputs and
  outputs. Composites (sums, products, compositions) check once at their own boundary.
- `is_hermitian()` is decided structurally where possible (`R.H @ R`, `L.H @ V @ L`,
  symmetric block matrices, diagonal operators on a weighted space).
  `MatrixFreeLinOp(..., hermitian=True)` declares it.
- `LinOp` endpoints need only a `VectorSpace`. Operations that need more
  (materialization, batching, the metric adjoint) raise `CapabilityError` naming the
  missing capability instead of an `AttributeError`.
- `lanczos_smallest` and `expm_multiply` work on custom (non-coordinate) spaces
  through space algebra.
- `checked_method` also checks an argument passed by keyword.
- Scalar results of backend operations are 0-d arrays on every backend.
- A broken optional backend warns and is skipped instead of breaking
  `import spacecore`. `CuPyOps` was rebuilt on `NumpyOps` (not yet run on a GPU).

### Fixed

- Pickling a `TreeSpace` or a `StackedSpace`.
- `power_iteration` on a complex Hermitian operator under `jax.jit`; `cg`'s breakdown
  tolerance is real.
- `StackedSpace` of a complex `ElementwiseJordanSpace` in a real context.
- `torch.compile` with the traced check level at `"cheap"`.
- `InnerProductSpace.geometry` is never `None`; it defaults to Euclidean.
- `Element` builds no dense form at `check_level="none"`; without `densify`, fallback
  arithmetic raises `CapabilityError`.
- Proximal helpers accept traced step sizes at `check_level="none"` and use real
  thresholds in complex diagonal geometry; thresholding works on Torch.
- Krylov solvers use a space's `ones()` for the default start and ask for an explicit
  start (and iteration budget) on non-coordinate spaces instead of failing on `shape`.

## [0.4.3] — 2026-09-12

### Removed

- **`jax_pytree_class` is removed from the public API** (breaking). Pytree
  registration is no longer a JAX-named decorator applied by hand, but a
  backend-neutral registry: containers inherit `PyTreeNode` and each backend
  installs its own tree protocol (see *Added*). No replacement decorator is
  exported — a class becomes a pytree node by being a concrete `LinOp`,
  `Functional`, or one of the three pytree `Space` types. Code that decorated its
  own class should inherit `spacecore.backend.PyTreeNode` instead.
- **`SpectralLpNormFunctional` is removed** (breaking). A per-formula spectral
  class duplicates the value, the gradient, the pytree methods and the validation
  of its coordinate twin — it re-checked `p >= 1` that `LpNormFunctional` already
  enforces. The Schatten `p`-norm is now the spectral *lift* of the coordinate
  `p`-norm:

  ```python
  # before
  f = sc.SpectralLpNormFunctional(X, p)
  # after
  f = sc.spectralize(X, lambda s: sc.LpNormFunctional(s, p))
  ```

  `NuclearNormFunctional(X)` is unchanged as a named constructor and now returns a
  `SpectralFunctional` whose `base` is `LpNormFunctional(s, 1.0)`; code reading
  `f.p` should read `f.base.p`.

### Added

- **Backend-neutral pytree registration.** `PyTreeNode` (the capability mixin
  owning the `tree_flatten` / `tree_unflatten` contract), `PyTreeRegistry`, and
  `BackendOps.install_pytree_protocol()` — a plugin hook, no-op by default, that a
  backend implements to teach its transform machinery to see inside SpaceCore
  containers. The registry wires the class × backend cross-product with
  back-fill in both directions, so registration no longer depends on import order.
  `LinOp` and `Functional` now carry the capability on their bases, so every
  concrete subclass — including user-defined ones — is registered automatically.
- **Torch is now a transform-capable backend.** `TorchOps.install_pytree_protocol`
  registers containers with `torch.utils._pytree`, so a Torch-backed operator can
  flow through `torch.compile` and `torch.func` as a traced argument rather than an
  opaque leaf. One registration also covers `torch.utils._cxx_pytree`.
- **`SpectralFunctional`, `spectralize`, `eigenvalue_space`** — lift **any**
  symmetric coordinate functional onto a Jordan spectrum (Lewis's theorem), instead
  of hand-writing a class per formula. `spectralize(X, NegativeEntropyFunctional)`
  is the von Neumann entropy; `SquaredL2NormFunctional` lifts to the squared
  Frobenius norm, `HuberFunctional` to its spectral analogue. The base functional
  must be symmetric — eigenvalues have no canonical order, so a non-symmetric `f`
  makes `f(lambda(X))` ill-defined rather than merely mis-differentiated.
- **`RealifiedFunctional` and `realify`** — view a complex-domain functional over
  stacked real coordinates `(Re v, Im v)`, for optimizers that assume a real vector
  space. The real gradient is `(Re g_v, Im g_v)` with `g_v` the *coordinate*
  gradient, so the metric correction stays where ADR-010 put it. `realify` is a
  no-op on an already-real domain.
- **`OpsRegistry`** — the backend registry extracted out of `Contextual`, which now
  holds ambient policy only. Instantiable, so registration is testable without the
  process-wide singleton; `register_ops` still raises `ContextConflictError` on a
  duplicate family.
- **`BackendOps.complex_dtype`** — the inverse of `real_dtype`. Deriving it at the
  call site is not portable: NumPy promotes `float32` against a Python complex to
  `complex128`, while JAX and Torch give `complex64`.

- **`ProductFunctional` and `make_functional_product`** — the functional algebra
  becomes multiplicative. `F * G` is the pointwise product `F(x) * G(x)` on a
  shared domain, with the product-rule Riesz gradient

  ```
  grad(F·G)(x) = conj(G(x))·grad F(x) + conj(F(x))·grad G(x)
  ```

  combined through the domain's own `scale`/`add` (a domain element may be a
  pytree), and a `value_and_grad` that evaluates each factor once. Deliberately
  **binary**: the product rule is a two-factor law, and `(F*G)*H` expresses the
  n-ary case at the same cost. The conjugations are identities for the usual
  real-valued factors.
- **`ConstantFunctional` and `make_constant_functional`** — the constant map
  `x -> c`, with zero gradient. This is the embedding of a scalar into the
  functional algebra, previously unrepresentable: the algebra had a zero element
  and an affine shift but no constant node. `make_constant_functional` collapses
  `c = 0` to `ZeroFunctional` so the additive identity keeps one representation.
- **`spacecore.opfamily`: `OperatorFamily`, `FunctionalScaledOperator`,
  `make_functional_scaled_operator`** — `F * A` for a `Functional` and a `LinOp`
  is the functional-weighted map `m(x) = F(x) A x`. That map is **not linear**
  (both the scale and the direction move with `x`), so it is deliberately *not* a
  `LinOp`; it is a point-indexed *family* `x -> A_x`, of which a `LinOp` is the
  constant case. Freezing the point recovers linearity, and each point carries
  two different operators:

  - `m.at(x)` — the frozen member `F(x) · A`, an ordinary `ScaledLinOp` that
    composes, sums and has an adjoint;
  - `m.linearize_at(x)` — the derivative `Dm(x)[h] = <grad F(x), h>·Ax + F(x)·A h`,
    with metric adjoint `<Ax, w>_Y·grad F(x) + conj(F(x))·A^# w`, for Newton-type
    steps.

  They differ by exactly a rank-one term and coincide only when `F` is constant.
  A `ConstantFunctional` weight collapses to a plain `ScaledLinOp`, so the linear
  case is never forced through the non-linear type. The module is top-level
  because it depends on both `linop` and `functional`, and neither depends on it.
- **`checked_method(out_scalar=True)` / `out_batched_scalar=True`** — the codomain
  check for a `Functional`. `out_space=` names an attribute holding a `Space`, and
  a functional's codomain is the scalar *field*, reported only as a string, so the
  decorator that guards every `LinOp` output had nothing to bind to and the check
  was hand-written per subclass. `out_scalar` asserts `shape == ()`;
  `out_batched_scalar` asserts `(N,)` with `N` read from the input named by
  `in_space`, which it therefore requires.
- **`Space.scalar_field`, `Space.declared_scalar_field`, `Space.check_scalar`** —
  the field of scalars a space is closed under, *declared* rather than inferred
  from the dtype. It defaults to `field`; `HermitianSpace` declares `"real"`,
  because complex Hermitian matrices have complex entries but form a **real**
  vector space (`i·H` is anti-Hermitian).

### Changed

- **`check_level` is a property of the bound object, not of `Context`** (breaking).
  `Context(ops, dtype=..., check_level=...)` and the deprecated `enable_checks=`
  argument are gone; `Context` is now exactly `(ops, dtype)`. Pass `check_level=`
  to the space / operator / functional constructor, or set it ambiently with
  `set_check_level` / `use_check_level`. Two contexts differing only in strictness
  are now correctly the same context.
- **`spacecore._contextual` is now `spacecore.contextual`** (breaking), and
  `Context` moved out of `spacecore.backend`. The top-level `spacecore.Context`
  re-export is unchanged.
- **Ambient context and check level are scoped with `contextvars`.**
  `use_context` / `use_check_level` install a `ContextVar` override unwound by
  `Token`, so nesting is exact and concurrent threads or async tasks cannot clobber
  one another. `set_context` / `set_check_level` still write the process-wide
  baseline. The backend registry deliberately stays global — scoping it would make
  a backend registered inside a `with` block vanish on exit.
- **`available_ops()` is memoized and returns a tuple** rather than a list.
  Discovery attempts a real import per optional backend and scans entry-point
  metadata; it ran three times per `import spacecore`. A tuple because the cached
  value is shared.

- **`Functional.__mul__` / `__rmul__` now dispatch on the operand type.** A scalar
  still gives `ScaledFunctional`; a `Functional` now gives the pointwise product
  and a `LinOp` the functional-weighted family. Previously both returned
  `NotImplemented`, so `F * G` and `F * A` raised `TypeError`. Operands that are
  neither scalar-like nor `Functional` nor `LinOp` still defer to the reflected
  operation.
- **Functional outputs are checked as scalars at `standard` and above.** 17
  `value` and 3 `vvalue` implementations carry the new decorator flags, replacing
  four hand-written `_checks_at_least("standard")` / `_check_scalar_shape` bodies
  with one implementation. The level matches what those call sites already used —
  `cheap` deliberately does not run it. Cost is ~0.5 µs per `value` call, and
  nothing at `check_level="none"`, which still short-circuits before any check.
  `MatrixFreeLinearFunctional.vvalue` keeps its own check: it permits several
  leading batch axes, which is broader than the single-axis contract `vvalue`
  documents. `RealifiedFunctional.value` is checked on its output only — its input
  is validated against the *complex* domain by the inner functional.
- **`_check_scalar_shape` distinguishes single from batched output** in its error
  message ("Expected scalar output" vs "Expected scalar batch output"). It said
  "batch" unconditionally, which was harmless while it guarded four batched paths
  and misleading now that it guards ~20 mostly single-element ones.
- **`HermitianSpace.scale` / `scale_batch` reject a non-real multiplier**
  (breaking, at `standard` and above). `scale(1j, H)` returned a skew-Hermitian
  array still typed as an element of `Herm(n)`; the error surfaced at some later
  membership check, or never at `check_level="none"`. Only a *provably* non-real
  multiplier is refused, so a traced scalar under `jax.jit` still passes. `field`
  remains dtype-derived and still drives equality and repr: a real-dtype and a
  complex-dtype `Herm(n)` are genuinely different spaces.

### Fixed

- **A present-but-broken optional backend no longer aborts `import spacecore`.**
  `spacecore.backend` eagerly imported the JAX subpackage to reach
  `jax_pytree_class`, so an installed-but-unimportable backend raising anything
  other than `ModuleNotFoundError` — a shadowed `cupy`, a partially-installed
  `jax` — propagated out of the import. Discovery is now the only path into a
  backend package, and it warns and skips instead.
- **One broken backend now warns once, not once per discovery call.**

- **`ComposedFunctional` now has a gradient.** `F.compose(A).grad(x)` raised
  `NotImplementedError`: the node implemented `value` but not the chain rule,
  though `LinOp.rapply` already provides the metric adjoint it needs. Added
  `grad`, a fused `value_and_grad`, and a batched `vgrad`, with cores registered
  in the `composed-functional` kernel set:

  ```
  grad(F o A)(x) = A^#(grad F(A x))
  ```

  `rapply` **is** `A^#` (ADR-009), so no Riesz map is applied on top of it —
  that would count the geometry twice — and no explicit conjugation appears,
  because the adjoint identity absorbs it. `value_and_grad` applies `A` once and
  shares the image, where the inherited default applied it twice. The typed
  specializations in `make_functional_composed` (`InnerProductFunctional`,
  `LinOpQuadraticForm`) were unaffected, and are used as a cross-check on the
  generic node.
- **`scalar_eq` no longer swallows every exception.** It wrapped its comparison in
  a bare `except Exception: return False`, so a raising `__eq__` was silently
  reported as inequality. Narrowed to `TypeError` — the base class of JAX's
  `TracerBoolConversionError` and of any "cannot reduce to a concrete bool"
  failure — which keeps the intended verdict for an abstract scalar (undecidable,
  so canonicalization is skipped and the expression tree stays unfolded but
  correct) while letting a genuinely broken `__eq__` propagate.

## [0.4.2] — 2026-07-01

### Added

- **Jordan spectral primitives** on every Jordan-algebra space: `trace`,
  `determinant`, and the algebra identity `unit()`, derived from the spectrum and
  batch-axis preserving. Hermitian `trace` reads the diagonal (no eigendecomposition);
  tree/stacked spaces are direct sums, so `trace` is additive and `determinant`
  multiplicative (#56).
- **Lazy functional algebra** mirroring `LinOp`: `SumFunctional`, `ScaledFunctional`,
  `ShiftedFunctional` (affine `F + c`), and `ZeroFunctional`, wired to
  `Functional.__add__` / `__sub__` / `__neg__` / `__mul__` / `__rmul__` and the
  `make_functional_sum` / `make_scaled_functional` / `make_shifted_functional`
  factories. Gradients combine through the domain's `add`/`scale` (metric-correct on
  tree/stacked/weighted domains), and a complex scalar conjugates on the gradient
  side (#60).
- **`Functional.value_and_grad`** — a fused evaluator (base default returns
  `(value, grad)`; subclasses may override with a single-pass AD) — and
  `value`/`grad` now accept auxiliary `*args, **kwargs` (#51).
- **Structure-preserving tree spectra**: `TreeSpace.spectrum(x, structured=True)`
  returns a `treedef`-shaped tree of per-leaf eigenvalues, and
  `TreeSpectralDecomposition` carries the `treedef` with a `to_tree()` view. The
  flat `spectrum(x)` is unchanged (#58).

### Changed

- **`minimize_optax` is now a compiled, convergence-aware driver** (breaking): the
  whole loop runs inside `jax.jit(jax.lax.while_loop(...))` with the fused
  `value_and_grad` cached once per iteration; on-device `grad_norm <= tol` and
  finiteness stopping; four-column progress logging (iteration · value · ΔF ·
  grad norm) + a preallocated history buffer with post-hoc `progress_callback`
  replay; an optional `project` retraction hook; and a rich `OptaxResult`
  (success/status/message/iters/`nfev`/`njev`/`n_linesearch_steps`/history/timing/
  `x_element`). The old fixed-`steps` eager loop is removed (#54).

## [0.4.1] — 2026-06-28

### Added

- The **`bench` benchmark submodule** is brought under version control and
  aligned to the agreed 0.4.1 micro-surface (ADR-023,
  `docs/dev/0.4.1-bench-surface.md`): probes measure per-call SpaceCore overhead
  against a hand-optimal pure-array-library bare, across `space` / `linop` /
  `functional` only (linalg, the synthetic kernel-comparison probes,
  `check_member`, tree-space, and generated-linop probes removed). New
  **configuration-regime axis** (`baseline` / `dispatch` / `dispatch_cache` /
  `verify`) times the same probe under the ADR-016 dispatch and ADR-022 caching
  toggles, recording a within-run `regime_speedup`; block operators are measured
  uniform **and** ragged. The interactive HTML dashboard gains a problem-size
  range slider, a backend/family/status/size/check/search/speedup filter set
  that drives a fully **filter-reactive** summary and diagnosis section, a
  bottom-of-page tag legend, and zero-count-status hiding. Every backend runs in
  float64 for a fair comparison against the NumPy reference (JAX via
  `enable_jax_x64`, Torch via `enable_torch_x64`); the sole exception is Apple
  MPS (float32-only hardware), where the device probe builds a float32 case and
  the correctness gate widens accordingly. The float64-aware tolerance is shared
  by the verdict and diagnosis layers. **JAX is benchmarked only at
  `check_level="none"`** and **jits both the SpaceCore call and the bare
  reference**, comparing their post-compile steady state (the warmup absorbs
  compilation, so the speedup is jitted-vs-jitted with compilation excluded);
  each side's compile latency is recorded and reported separately (two
  `sc compile` / `bare compile` columns). The pair is resolved **symmetrically** —
  if either side is not jittable, both are timed eagerly, so a comparison is never
  eager-vs-jitted. Tooling only — `spacecore` never imports `bench`.
- ADR-016 optimized-kernel **dispatch** is accepted and implemented (off by
  default). `KernelSpec` gains `dispatch_key`, `priority`, and an optional
  shape-only `cost` estimator (`KernelCost`); a spec that names a `dispatch_key`
  with `rtol == atol == 0` is *dispatch-eligible*. `KernelRegistry` indexes the
  eligible specs by key (descending `priority`) and rejects two eligible specs
  that share a key at equal priority (`DispatchAmbiguityError`). A single
  `spacecore.kernels.dispatch(key, *args, generic=…, ctx=…)` entry point selects
  the first applicable, affordable spec or runs the inline `generic` fallback.
  `dispatch_mode` (`off`/`on`/`verify`) is settable process-globally
  (`set_dispatch_mode`) and per-scope (`dispatch_mode(...)` context manager);
  `check_level="strict"` implies `verify`. A materializing fast path is gated by
  a memory budget computed from `BackendOps.free_memory_bytes()` and
  `set_memory_budget_fraction` — no estimate or no budget means no fuse. The
  composed apply chain (`linop.composed.apply`) and block-diagonal apply
  (`linop.block_diagonal.apply`) call sites are wired through `dispatch`; with
  dispatch off they are result-identical to the prior inline paths. The two
  `0.4.0` catalog specs stay explicit-entry (no `dispatch_key`); activating a
  routed spec under either key is a benchmark-gated follow-up.
- Three dispatch-eligible algebraic-optimization kernels (exact, `rtol=atol=0`):
  `composed-zero-annihilation` (a chain containing a zero map collapses to
  `codomain.zeros()`) and `composed-identity-elision` (skip identity leaves)
  under `linop.composed.apply`, and `block-diagonal-uniform-dense-batched`
  (uniform flat-dense blocks fold into one batched `matmul`) under
  `linop.block_diagonal.apply`. The block kernel is *materializing*: it carries a
  shape-only `KernelCost` and the dispatcher gates it on the memory budget. All
  three route only under `dispatch_mode("on"/"verify")`; dispatch stays off by
  default. Each has a correctness reference and a `python -m bench` probe.
- `NumpyOps.free_memory_bytes()` reports available system RAM via `psutil` (now a
  required core dependency), so the dispatcher's memory gate can size
  materializing fast paths on the CPU backend.
- Five more dispatch-eligible batched-matmul kernels (exact, `rtol=atol=0`,
  NumPy-only until cross-backend bit-exactness is verified) extend the catalog to
  the adjoint and batched directions, each wired through `dispatch` at its own new
  key with a shape-only `KernelCost` and a `Class::method` correctness reference:
  `block-diagonal-uniform-dense-batched-rapply` / `-vapply` / `-rvapply` (under
  `linop.block_diagonal.rapply` / `.vapply` / `.rvapply`) and the broadcast-no-sum
  folds `stacked-uniform-dense-batched-apply` /
  `sum-to-single-uniform-dense-batched-rapply` (under `linop.stacked.apply` /
  `linop.sum_to_single.rapply`). The adjoint folds exploit the Euclidean-flat
  adjoint and so guard on `EUCLIDEAN_FLAT`; the batched folds use the dense core's
  transpose-on-right orientation. All five reuse one shared
  `spacecore.kernels.specs._batched` helper (stack uniform flat-dense matrices into
  a single batched `matmul`) instead of duplicating the fold. The
  `BlockDiagonalLinOp` (`rapply`/`vapply`/`rvapply`), `StackedLinOp` (`apply`) and
  `SumToSingleLinOp` (`rapply`) call sites are wired through `dispatch`;
  dispatch-off is result-identical to the prior inline paths. Off by default.
- `SparseLinOp` is confirmed to need no dispatch spec: every direction is already a
  single optimal backend call — one SpMV for `apply`/`rapply` and one batched SpMV
  over the stacked right-hand side for `vapply`/`rvapply` — so the reserved
  `linop.matvec.sparse` key stays inert (a spec would add only dispatch overhead).
- ADR-021 **lazy-operator-algebra `fuse()`** (Tier-2 explicit simplification):
  `LinOp.fuse(*, materialize=False)` collapses each maximal subtree of dense
  operators into a single materialized `DenseLinOp` — a composition becomes the
  matrix product `M_A @ M_B`, a scalar folds into the matrix, a sum of dense terms
  is added into one matrix, an adjoint fuses its operand, and block/tree operators
  fuse each component (so a composed-dense block becomes foldable by the
  block-diagonal dispatch spec). It is mathematically equal to the original up to
  floating-point rounding (fusion reassociates the arithmetic) and is
  adjoint-consistent on any geometry — the shared middle-space Riesz maps cancel,
  so fusion is not restricted to Euclidean spaces. A matrix-free operand is
  **never** densified by the default `fuse()`; `fuse(materialize=True)` is the
  explicit opt-in that densifies it (via the `to_dense` basis probe) so an
  enclosing expression can collapse. Lives in `spacecore.linop`, separate from the
  ADR-016 dispatch layer.
- ADR-022 **materialized-form cache** for the uniform batched folds: the
  input-independent stacked block-matrix array `ops.stack([matrix(p) for p in
  parts])` is now built once and reused across applies instead of re-stacked every
  call. `BlockDiagonalLinOp`, `StackedLinOp`, and `SumToSingleLinOp` carry their
  `parts` in a `spacecore.kernels.CachedStackParts` tuple that memoizes the stack
  per matrix accessor (`_A2` apply, `_A2H` adjoint, `_A2T`/`_A2H.T` batched), so a
  routed fold pays one `matmul` with no re-stack. The memo is built lazily on first
  optimized use (NumPy-only, and only while dispatch is `on`/`verify`), so the
  default `off` path is untouched. It is a derived value: excluded from operator
  identity (`__eq__`/`__hash__`) and from the pytree (`tree_flatten` re-normalizes
  `parts` to a plain tuple, so a round-trip rebuilds an empty cache), and a
  matrix-free operand is never cache-materialized (the fold is inapplicable). The
  dispatcher stays stateless. Dispatch-decision caching remains out of scope
  (ADR-022 §"Decision caching").

### Fixed

- Corrected stale `correctness_ref` node ids on two shipped `KernelSpec`s
  (`composed-chain-apply`, `block-diagonal-dense-apply`) that named non-existent
  module-level test nodes instead of the real `Class::method` ids (ADR-016
  requires the reference pin an existing test).

## [0.4.0] — 2026-06-24

SpaceCore 0.4.0 stabilizes the typed linear-algebra core as a validated
algebra of structured mathematical objects. It ships a public check-policy,
ADR-015 Stage 1 dtype/field contract, the `TreeSpace` finite direct-product
abstraction, block-structured LinOps on tree domains, an everyday functional
and proximal toolbox, external optimizer adapters, reusable test generators,
and a full backend conformance matrix with deviation catalog.

### Added

- ADR-018 **external optimizer adapters** in the new `spacecore.optimize`
  subpackage: `minimize_scipy(F, x0, *, method="L-BFGS-B", jac=True, **kw)` and
  `line_search_scipy(F, x, d, **kw)` drive `scipy.optimize`, and
  `minimize_optax(F, x0, optimizer, *, steps, callback=None)` runs the canonical
  optax update loop with pytree pass-through. Each adapter evaluates the
  objective through `F.value` and converts the metric (Riesz) gradient `F.grad`
  to the coordinate gradient external optimizers expect with
  `X.riesz(F.grad(x))` — the identity on a Euclidean space and mandatory on a
  weighted one, defusing the study's silent metric-gradient trap once and
  centrally. The external optimizer owns iteration, line search, and
  convergence; the SciPy adapters reject complex domains and document the
  structure/geometry/field lost at the boundary. `minimize_scipy` returns the
  SciPy `OptimizeResult` with an added `x_element` field (the minimizer
  unflattened into `F.domain`); `minimize_optax` requires a JAX-backed domain and
  the optional `optax` extra (`pip install spacecore[optax]`). Per ADR-018,
  jaxopt/BlackJAX/pymanopt seams stay as tutorials, not shipped adapters.
- ADR-019 everyday functional and proximal toolbox in the new
  `spacecore.functional.tools` subpackage (re-exported from
  `spacecore.functional` and the top-level `spacecore` namespace): named
  constructors over the existing `Functional` machinery, with no new core type
  hierarchy. `least_squares(A, b, *, weights=None, scale=0.5)` returns a
  `LinOpQuadraticForm` for `scale·‖Ax−b‖²` (default `½‖Ax−b‖²`, with optional
  diagonal residual weights). New battery functionals `SquaredL2NormFunctional`,
  `LpNormFunctional`, `L1NormFunctional`, `NegativeEntropyFunctional`,
  `KLDivergenceFunctional`, and `HuberFunctional` are coordinate objectives whose
  gradients are the metric (Riesz) gradient under the domain geometry.
  `SpectralLpNormFunctional` (with the `NuclearNormFunctional` wrapper) is the
  spectral analogue — the Schatten-`p` norm of a Jordan spectrum (`HermitianSpace`
  eigenvalues), a spectral function whose gradient is reconstructed through the
  ADR-012 `from_spectrum` API; on an elementwise Jordan space it coincides with
  `LpNormFunctional`. A closed-form proximal primitive
  `generalized_shrinkage(X, *, c, x0, eps, lam=0.0, nonneg=False)` solves the
  separable forward–backward subproblem in the space metric (per-coordinate
  threshold `τᵢ = λ/(2 ε wᵢ)` on a diagonal metric; it **raises** on a
  non-diagonal metric rather than returning a wrong separable answer), with the
  named wrappers `prox_l1`, `prox_l2sq`, and `project_nonneg`. The
  `IndicatorFunctional`/`project_C` surface reserved by ADR-019 is deferred to
  ADR-020 (`Set`).
- `HermitianSpace.eig_to_dense` (and therefore `from_spectrum`, `psd_proj`, and
  `spectral_apply`) now symmetrizes the `U diag(·) U^*` reconstruction before the
  membership check, so a zero-tolerance Hermitian space no longer rejects its own
  spectral reconstruction over a few-ULP floating-point skew.
- Public `check_level` policy literal (`"none"`, `"cheap"`, `"standard"`,
  `"strict"`) with `CHECK_LEVELS` ordering and `_checks_at_least` dispatch
  across spaces, LinOps, functionals, and solver preconditions.
- `Space.field` exposing a `Literal["real", "complex"]` mathematical
  contract derived from the context dtype; capability guards now consult
  `Space.field` instead of inspecting precision-bearing dtypes.
- `TreeSpace` finite direct-product space organized by an `optree`
  definition; `TreeElement` ordered-leaf binding; `TreeSpace.from_leaf_spaces`
  flat-tuple shortcut.
- `BlockDiagonalLinOp` and `BlockMatrixLinOp` over `TreeSpace` domains
  including metric-adjoint behavior; `TreeLinOp` base class for tree-shaped
  operators.
- Reusable test generators under `tests/generators/` for spaces, LinOps,
  functionals, and linalg references; contributor guide at
  `docs/dev/contributing/linop_generators.md`.
- `spacecore.kernels` subpackage with the optimized-kernel registration
  policy. Two demonstration kernels ship in 0.4.0: `composed-chain-apply`
  (skips the per-link `@checked_method` wrapper for a flat chain of LinOps)
  and `block-diagonal-dense-apply` (tight ``ops.matmul`` loop over dense
  block leaves). Both have correctness references and bench cases. No
  dispatch or fusion is wired in 0.4.0: the ADR-016 dispatch mechanism is
  implemented but ships **off by default** and dormant, with no production
  routing (see Unreleased).
- Unified benchmark framework at `python -m bench` (subcommands `run`,
  `compare`, `plot`, `summary`, `list`) with generator-driven probes in
  `bench/_operations.py`, peak-memory recording in
  `bench/harness.py:measure_peak_memory`, fixed seeds `(0, 1, 2, 3)`, and
  a self-contained interactive Plotly dashboard at `bench/_dashboard.py`.
- Kernel policy doc at `docs/source/design/kernels_policy.rst`.
- Backend conformance matrix at `docs/source/design/backend_conformance.rst`
  with per-op tolerance harness in `tests/backend/_conformance.py`,
  systematic NumpyOps reference (`tests/backend/test_conformance_numpy.py`),
  cross-backend parity (`tests/backend/test_conformance_cross_backend.py`),
  and dedicated modules for optional args, conversion, dtype promotion,
  field consistency, vmap, and JIT.
- Operator apply cores are organized as a *core-kernel* layer in the
  `spacecore.kernels` subpackage instead of inline in each operator class. The
  check-free cores of `apply`/`rapply`/`vapply`/`rvapply` for **every** operator
  with a fast path — the composite algebra (`ComposedLinOp`, `ScaledLinOp`,
  `SumLinOp`, the adjoint view, `IdentityLinOp`, `ZeroLinOp`, `MatrixFreeLinOp`)
  and the concrete leaves (`DenseLinOp`, `DiagonalLinOp`, `SparseLinOp`) — now
  live as concrete functions in the kernels subpackage (`kernels/algebra.py`,
  `kernels/dense.py`, `kernels/diagonal.py`, `kernels/sparse.py`). Operators
  bind them by declaring the `@core_kernels("...")` class decorator (rules in
  `spacecore/kernels/_core.py`); the base `LinOp` cores remain the generic
  fallback for operators without a registered kernel. Binding is static
  (class-definition time), so routing through the kernel registry costs nothing
  per call — leaf-operator apply latency is unchanged. The lazy-algebra cores
  additionally validate membership only once at the boundary instead of
  re-validating every intermediate link, and `ComposedLinOp` caches a flattened
  `_apply_chain` at construction so a deep `A @ B @ C @ ...` runs one loop rather
  than re-walking the binary tree (a depth-16 composition applies ~9x faster than
  the per-link-checked path and scales flat with depth). All results are
  numerically identical. Public API: `core_kernels`, `CoreKernelSet`,
  `register_core_kernels`, `get_core_kernels`, `core_kernel_names` from
  `spacecore.kernels`.
- Iterative linalg solvers (`cg`, `lanczos_smallest`, `lsqr`, `power_iteration`)
  consume the check-free operator/space cores in their hot loops. They validate
  the operator and right-hand side once, at entry, then run the iteration through
  the resolved cores — eliminating the per-iteration membership validation that
  dominated eager-backend runtime (CG at `check_level="standard"` is ~3.4x faster
  on NumPy and now matches `check_level="none"`). Resolution is safe: a core is
  used only when it is consistent with the public method (`linalg/_utils.py`
  `resolve_core`/`SpaceCoreOps`), so a user space that overrides `inner` with a
  custom geometry without overriding `_inner_core` keeps its override. Results are
  numerically identical.
- The `spacecore.kernels` subpackage is reorganized into two subpackages by kind:
  `spacecore.kernels.core` (the check-free apply/eval cores + the `core_kernels`
  binding rules) and `spacecore.kernels.specs` (the benchmarked `KernelSpec`
  layer). Public names are re-exported from `spacecore.kernels`, so
  `spacecore.kernels.core_kernels`, `spacecore.kernels.CoreKernelSet`, and
  `spacecore.kernels.KernelSpec`/`registry` resolve unchanged.
- The same core-kernel organization now covers the `spacecore.functional`
  submodule. The check-free `value`/`grad`/`vvalue`/`vgrad` cores for
  `InnerProductFunctional`, `MatrixFreeLinearFunctional`, `LinearFunctional`,
  `LinOpQuadraticForm`, and `ComposedFunctional` live in
  `spacecore/kernels/functional.py`; the functionals bind them via
  `@core_kernels("...")`. `CoreKernelSet` gained `value`/`grad`/`vvalue`/`vgrad`
  fields alongside the LinOp `apply`/`rapply`/`vapply`/`rvapply` ones, and the
  base `Functional` carries the generic core fallbacks. Composite functionals now
  reach their operands' cores instead of re-validating intermediates — e.g.
  `LinOpQuadraticForm.value` validates its input once rather than once per
  sub-term (`Q.apply` + `linear.value`), and `ComposedFunctional` evaluates
  `F._value_core(A._apply_core(x))`. Results are numerically identical.
- `BackendOps.hstack`, `vstack`, `dstack`, and `column_stack` array-stacking
  helpers delegating to the backend's native routines, alongside the existing
  `stack`.
- `BackendOps.vectorize` for elementwise vectorization of a scalar Python
  function over array arguments. Delegates to the backend's native
  `vectorize` (NumPy, JAX, CuPy) and uses a portable Python-loop fallback on
  backends without one (Torch). Closes the previously unimplemented
  `ops.vectorize` fallback used by `spectral_apply`.
- Backend deviation catalog at `docs/source/design/backend_deviations.rst`.
- Batching test policy at `docs/source/design/batching_test_policy.rst`.

### Changed

- Spaces, LinOps, and functionals dispatch optional checks via
  `_checks_at_least`; `cheap` covers shape/dtype/backend/tree-structure,
  `standard` adds membership and Hermitian checks, `strict` adds bounded
  expensive probes (matrix-free adjoint identity, CG positive-curvature
  probe).
- `Context.dtype` is documented as the representation default; `Space.field`
  is the mathematical contract derived from it.

### Removed

- `ProductSpace` was removed in favor of `TreeSpace`. Tuple-style products
  use `TreeSpace.from_leaf_spaces((X1, X2, ...))`; nested / dict /
  namedtuple structures use `TreeSpace(template, leaf_spaces)` or
  `TreeSpace.from_template`.
- `ProductLinOp` was renamed to `TreeLinOp`. `ProductStructure`,
  `TupleStructure`, `PytreeStructure`, `ProductStructureCheck`, and
  `ProductComponentCheck` were removed; tree-structure handling and leaf
  validation are owned by `TreeSpace`.
- Conversion (`ctx.asarray` and construction helpers) refuses silent
  complex-to-real narrowing per ADR-015 Stage 1.

### Deprecated

- `enable_checks=True/False` is deprecated in favor of `check_level`:
  `True` maps to `"standard"`, `False` maps to `"none"`. Passing both
  raises `TypeError`. `enable_checks` continues to work in 0.4.0 but will
  be removed in a future release.

### Fixed

- Corrected the matrix-free adjoint contract so `MatrixFreeLinOp` and its
  adjoint view use user-supplied forward and reverse callables directly,
  without applying matrix-backed Riesz-map adjoint corrections.
- `ComposedLinOp`, `ScaledLinOp`, and `SumLinOp` now implement structural
  `is_hermitian()` inference. A Gram product `R.H @ R` (or `L @ L.H`) reports
  `True` in any geometry, a real-scaled operator propagates its operand's
  verdict, and a sum of provably-Hermitian terms reports `True`. The checks
  are cheap, conservative, and never assert `False`, so the normal operator
  `A.H @ A + lam * Identity` is now correctly recognized as self-adjoint
  instead of reporting `None`.
- `cg` now rejects an operator that is *provably* non-self-adjoint in its
  geometry (`A.is_hermitian() is False`) at entry with a clear `ValueError`,
  matching the guard already used by `power_iteration`, `lanczos_smallest`,
  and `expm_multiply`. Previously, at the default check level, `cg` would
  silently accept (for example) a symmetric matrix on a weighted
  inner-product space — which is not self-adjoint under the weighted inner
  product — and return a confusing `converged=False` result. Operators with
  unknown Hermiticity (`is_hermitian() is None`, e.g. matrix-free) are still
  accepted unchecked.

### Known limitations

- Iterative solvers (`cg`, `lsqr`, `lanczos_smallest`, `power_iteration`,
  `expm_multiply`) remain unbatched. Batched-input invocations raise a
  clear shape error; explicit batched solver entry points are deferred to
  0.5.0.
- ADR-015 Stage 2 (operand-dtype-preserving `Context.asarray`, opt-in
  exact dtype membership, operand-dtype solver workspaces) is deferred to
  0.5.0.
- Strict check level currently inherits the standard space-membership
  semantics; additional spectral / metric probes at the space layer are
  deferred to 0.5.0.

## Older releases

0.3.1 and earlier: [docs/dev/changelog-archive.md](docs/dev/changelog-archive.md).
