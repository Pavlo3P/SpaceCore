"""Behavioral tests for what each ``check_level`` actually enforces.

Drives real spaces, linear operators, functionals, and solvers to pin which
invariants each level (``none``/``cheap``/``standard``/``strict``) checks or
skips end-to-end. The level is a property of the context-bound object, so every
case sets it through the object's ``check_level=`` keyword rather than through
the :class:`spacecore.Context`.

Book justification: ``check_level`` is a *contract* about which invariants are
enforced, so it is tested as a contract rather than by inspecting internals
(Hunt & Thomas, *The Pragmatic Programmer*, tip 37). Strict levels must assert
states believed impossible while lenient levels must not — assertive
programming / fail-fast (same source, tips 38-39; Ousterhout, *A Philosophy of
Software Design*, "when to crash"). Numerical precision is treated as part of
correctness across levels (Irving et al., *Research Software Engineering with
Python*).
"""
import numpy as np
import pytest

import spacecore as sc
from spacecore._checks import normalize_check_level
from spacecore.backend import PyTreeNode


def _ctx(dtype=np.float64) -> sc.Context:
    return sc.Context(sc.NumpyOps(), dtype=dtype)


def test_check_level_public_api_and_legacy_mapping():
    ctx = _ctx()

    assert sc.CHECK_LEVELS == ("none", "cheap", "standard", "strict")
    assert sc.DenseCoordinateSpace((2,), ctx).check_level == "standard"
    assert sc.DenseCoordinateSpace((2,), ctx, check_level="cheap").check_level == "cheap"
    assert sc.DenseCoordinateSpace((2,), ctx, check_level="strict").check_level == "strict"

    with pytest.raises(ValueError, match="Unknown check_level"):
        normalize_check_level("fast")


def test_derived_object_uses_the_least_expensive_source_level():
    ctx = _ctx()
    strict_space = sc.DenseCoordinateSpace((1,), ctx, check_level="strict")
    cheap_space = sc.DenseCoordinateSpace((1,), ctx, check_level="cheap")

    product = sc.TreeSpace.from_leaf_spaces((strict_space, cheap_space))

    assert product.check_level == "cheap"


def test_none_skips_optional_space_linop_and_batched_checks():
    ctx = _ctx()
    space = sc.DenseCoordinateSpace((2,), ctx, check_level="none")
    identity = sc.IdentityLinOp(space, ctx, check_level="none")
    invalid = ctx.asarray([1.0, 2.0, 3.0])
    invalid_batch = ctx.asarray([[1.0, 2.0, 3.0]])

    space.check_member(invalid)
    # The Element constructor does not check; at "none" the public methods only unwrap and wrap.
    assert identity.apply(sc.Element(space, invalid)).payload is invalid
    assert identity.vapply(sc.Element(space.stacked(1), invalid_batch)).payload is invalid_batch


def test_cheap_checks_shape_dtype_backend_and_tree_structure_only():
    ctx = _ctx(np.float32)
    vector = sc.DenseCoordinateSpace((2,), ctx, check_level="cheap")

    with pytest.raises(sc.SpaceValidationError, match="Expected shape"):
        vector.check_member(np.asarray([1.0, 2.0, 3.0], dtype=np.float32))
    with pytest.raises(sc.SpaceValidationError, match="Expected dtype"):
        vector.check_member(np.asarray([1.0, 2.0], dtype=np.float64))

    product = sc.TreeSpace.from_leaf_spaces((vector, vector), ctx)
    with pytest.raises(sc.SpaceValidationError, match="structure mismatch"):
        product.check_member([ctx.asarray([1.0, 2.0]), ctx.asarray([3.0, 4.0])])

    with pytest.raises(sc.SpaceValidationError, match=r"\$\[0\]"):
        product.check_member((ctx.asarray([1.0]), ctx.asarray([2.0, 3.0, 4.0])))


def test_standard_adds_recursive_and_hermitian_membership():
    ctx = _ctx()
    vector = sc.DenseCoordinateSpace((2,), ctx, check_level="standard")
    product = sc.TreeSpace.from_leaf_spaces((vector, vector), ctx)

    with pytest.raises(sc.SpaceValidationError, match=r"\$\[0\]"):
        product.check_member((ctx.asarray([1.0]), ctx.asarray([2.0, 3.0])))

    hermitian = sc.HermitianSpace(2, ctx=ctx, check_level="standard")
    with pytest.raises(sc.SpaceValidationError, match="not Hermitian"):
        hermitian.check_member(ctx.asarray([[1.0, 2.0], [0.0, 1.0]]))

    cheap_hermitian = sc.HermitianSpace(2, ctx=ctx, check_level="cheap")
    cheap_product = sc.TreeSpace.from_leaf_spaces((cheap_hermitian,), ctx)
    cheap_product.check_member((ctx.asarray([[1.0, 2.0], [0.0, 1.0]]),))

    standard_product = sc.TreeSpace.from_leaf_spaces((hermitian,), ctx)
    with pytest.raises(sc.SpaceValidationError, match=r"\$\[0\].*not Hermitian"):
        standard_product.check_member((ctx.asarray([[1.0, 2.0], [0.0, 1.0]]),))


def test_checked_method_and_batched_validation_follow_cheap_policy():
    ctx = _ctx()
    space = sc.DenseCoordinateSpace((2,), ctx, check_level="cheap")
    identity = sc.IdentityLinOp(space, ctx, check_level="cheap")

    invalid = ctx.asarray([1.0, 2.0, 3.0])
    invalid_batch = ctx.asarray([[1.0, 2.0, 3.0]])
    # Raw data is refused; membership is checked where the element is built and on the output.
    with pytest.raises(sc.SpaceValidationError, match="Expected an element"):
        identity.apply(invalid)
    with pytest.raises(sc.SpaceValidationError, match="Expected an element of a stack"):
        identity.vapply(invalid_batch)
    with pytest.raises(sc.SpaceValidationError, match="Expected shape"):
        space.element(invalid)
    with pytest.raises(sc.SpaceValidationError, match="Expected shape"):
        identity.apply(sc.Element(space, invalid))
    with pytest.raises(sc.SpaceValidationError, match="Expected shape"):
        space.stacked(1).element(invalid_batch)
    with pytest.raises(sc.SpaceValidationError, match="Expected shape"):
        identity.vapply(sc.Element(space.stacked(1), invalid_batch))


def test_functional_scalar_output_shape_is_standard():
    ctx = _ctx()
    cheap_space = sc.DenseCoordinateSpace((2,), ctx, check_level="cheap")
    cheap_functional = sc.MatrixFreeLinearFunctional(
        lambda _x: ctx.asarray([1.0]), cheap_space, ctx, check_level="cheap"
    )
    assert cheap_functional.value(cheap_space.element(ctx.asarray([1.0, 2.0]))).shape == (1,)

    standard_space = sc.DenseCoordinateSpace((2,), ctx, check_level="standard")
    standard_functional = sc.MatrixFreeLinearFunctional(
        lambda _x: ctx.asarray([1.0]), standard_space, ctx, check_level="standard"
    )
    with pytest.raises(ValueError, match="scalar output"):
        standard_functional.value(standard_space.element(ctx.asarray([1.0, 2.0])))


def test_strict_matrix_free_adjoint_probe_is_strict_only():
    ctx = _ctx()
    standard_space = sc.DenseCoordinateSpace((2,), ctx, check_level="standard")
    sc.MatrixFreeLinOp(
        lambda x: x,
        lambda y: ctx.asarray([0.0, 0.0]),
        standard_space,
        standard_space,
        ctx,
        check_level="standard",
    )

    strict_space = sc.DenseCoordinateSpace((2,), ctx, check_level="strict")
    with pytest.raises(ValueError, match="adjoint consistency check failed"):
        sc.MatrixFreeLinOp(
            lambda x: x,
            lambda y: ctx.asarray([0.0, 0.0]),
            strict_space,
            strict_space,
            ctx,
            check_level="strict",
        )


@pytest.mark.covers("MatrixFreeLinOp.from_coordinate_adjoint")
def test_strict_matrix_free_coordinate_adjoint_preserves_non_euclidean_metric():
    ctx = _ctx()
    domain = sc.DenseCoordinateSpace(
        (2,),
        ctx,
        geometry=sc.WeightedInnerProduct(ctx.asarray([2.0, 3.0])),
        check_level="strict",
    )
    codomain = sc.DenseCoordinateSpace(
        (2,),
        ctx,
        geometry=sc.WeightedInnerProduct(ctx.asarray([5.0, 7.0])),
        check_level="strict",
    )
    op = sc.MatrixFreeLinOp.from_coordinate_adjoint(
        lambda x: x,
        lambda y: y,
        domain,
        codomain,
        ctx,
    )

    y = codomain.element(ctx.asarray([3.0, 4.0]))
    np.testing.assert_allclose(op.rapply(y).value, ctx.asarray([7.5, 28.0 / 3.0]))


def test_linalg_keeps_square_invariant_and_adds_strict_cg_probe():
    ctx = _ctx()
    domain = sc.DenseCoordinateSpace((2,), ctx, check_level="none")
    codomain = sc.DenseCoordinateSpace((3,), ctx, check_level="none")
    rectangular = sc.ZeroLinOp(domain, codomain, ctx, check_level="none")
    with pytest.raises(ValueError, match="square LinOp"):
        sc.cg(rectangular, codomain.element(ctx.asarray([1.0, 1.0, 1.0])), maxiter=0)

    standard_space = sc.DenseCoordinateSpace((2,), ctx, check_level="standard")
    standard_negative = sc.DiagonalLinOp(
        ctx.asarray([-1.0, -1.0]), standard_space, ctx, check_level="standard"
    )
    sc.cg(standard_negative, standard_space.element(ctx.asarray([1.0, 1.0])), maxiter=0)

    strict_space = sc.DenseCoordinateSpace((2,), ctx, check_level="strict")
    strict_negative = sc.DiagonalLinOp(
        ctx.asarray([-1.0, -1.0]), strict_space, ctx, check_level="strict"
    )
    with pytest.raises(ValueError, match="positive curvature"):
        sc.cg(strict_negative, strict_space.element(ctx.asarray([1.0, 1.0])), maxiter=0)

@pytest.mark.covers("get_traced_check_level", "set_traced_check_level")
def test_validation_cap_restores_the_previous_policy():
    previous = sc.get_traced_check_level()
    try:
        for level in ("none", "cheap"):
            sc.set_traced_check_level(level)
            assert sc.get_traced_check_level() == level
        with pytest.raises(ValueError):
            sc.set_traced_check_level("unknown")
    finally:
        sc.set_traced_check_level(previous)


@pytest.mark.regression("pytree-check-policy")
def test_pytree_rebuild_preserves_policy_across_objects_and_block_operators():
    ctx = _ctx()
    leaf = sc.DenseCoordinateSpace((2,), ctx, check_level="none")
    eye = sc.IdentityLinOp(leaf, check_level="none")

    class FixedConstructor(sc.DenseCoordinateSpace, PyTreeNode):
        _fields = ("shape", "ctx")

        def __init__(self, shape, ctx):
            super().__init__(shape, ctx)

    with sc.use_check_level("cheap"):
        custom = FixedConstructor((2,), ctx)
    structures = (
        custom,
        sc.StackedSpace(leaf, 2, check_level="none"),
        sc.ElementwiseJordanSpace((2,), ctx, check_level="none"),
        sc.TreeSpace.from_leaf_spaces((leaf, leaf), ctx, check_level="strict"),
        sc.IdentityLinOp(leaf, check_level="strict"),
        sc.SquaredL2NormFunctional(leaf, check_level="strict"),
        sc.BlockDiagonalLinOp((eye, eye), check_level="strict"),
        sc.BlockMatrixLinOp(((eye,),), check_level="strict"),
    )
    with sc.use_check_level("standard"):
        for original in structures:
            children, aux = original.tree_flatten()
            rebuilt = type(original).tree_unflatten(aux, children)
            assert rebuilt.check_level == original.check_level, type(original).__name__


def test_pytree_reads_metadata_saved_before_policy_was_recorded():
    ctx = _ctx()
    leaf = sc.DenseCoordinateSpace((2,), ctx, check_level="cheap")
    space = sc.ElementwiseJordanSpace((2,), ctx)
    children, aux = space.tree_flatten()
    legacy = tuple((name, value) for name, value in aux if name != "check_level")
    with sc.use_check_level("standard"):
        assert type(space).tree_unflatten(legacy, children).check_level == "standard"

    eye = sc.IdentityLinOp(leaf)
    for block in (sc.BlockDiagonalLinOp((eye,)), sc.BlockMatrixLinOp(((eye,),))):
        children, aux = block.tree_flatten()
        assert type(block).tree_unflatten(aux[:2], children).check_level == "cheap"


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_compiled_pytree_uses_the_original_level(backend):
    if backend == "jax":
        jax = pytest.importorskip("jax")
        ctx = sc.Context(sc.JaxOps(), np.float32)
        compile_ = jax.jit
    else:
        torch = pytest.importorskip("torch")
        ctx = sc.Context(sc.TorchOps(), torch.float32)
        def compile_(f):
            return torch.compile(f, fullgraph=True)

    space = sc.ElementwiseJordanSpace((2,), ctx, check_level="none")

    def apply(space, x):
        # Rebuild the public pytree as transforms do before a numerical update.
        children, aux = space.tree_flatten()
        rebuilt = type(space).tree_unflatten(aux, children)
        return rebuilt.scale(2 if rebuilt.check_level == "none" else 3, x)

    x = space.element(ctx.asarray([1., -2.]))
    with sc.use_check_level("standard"):
        np.testing.assert_allclose(np.asarray(compile_(apply)(space, x).value), [2., -4.])


@pytest.mark.regression("jax-static-child-check-policy")
def test_jit_does_not_reuse_a_trace_across_child_check_levels():
    # Space equality ignores check levels, so the strict child reused the permissive child's trace.
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    ctx = sc.Context(sc.JaxOps(), jnp.float32)
    def stack(level):
        return sc.StackedSpace(sc.DenseCoordinateSpace((2,), ctx, check_level=level), 2, check_level="cheap")

    def checked(space, x):
        space.base.check_member(x)
        return x + 1

    previous = sc.get_traced_check_level()
    sc.set_traced_check_level("cheap")
    try:
        run = jax.jit(checked)
        run(stack("none"), jnp.zeros(3))
        with pytest.raises(sc.SpaceValidationError):
            run(stack("strict"), jnp.zeros(3))
        # Elements with their own flatteners carry the space as aux: the same applies.
        def space(level):
            return sc.DenseCoordinateSpace((2,), ctx, check_level=level)
        def tree(level):
            return sc.TreeSpace.from_template((0,), [space(level)])
        for make, good, wrong in ((space, jnp.zeros(2), jnp.zeros(3)), (tree, (jnp.zeros(2),), (jnp.zeros(3),))):

            @jax.jit
            def use(e):
                e.space.check_member(wrong)  # a valid element; only the traced check differs
                return 0

            use(make("none").element(good))
            with pytest.raises(sc.SpaceValidationError):
                use(make("strict").element(good))
    finally:
        sc.set_traced_check_level(previous)
