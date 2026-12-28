"""Tests for :class:`spacecore.BlockMatrixLinOp` — rectangular block matrices.

Checklist section 6:

* ``BlockMatrixLinOp(block_rows)`` infers ``TreeSpace`` domain/codomain and
  exposes ``domain.arity`` / ``codomain.arity`` from the block layout.
* ``apply`` sums each output row; ``rapply`` sums each transposed column.
* ``H`` is a structural adjoint (transposed layout, per-block ``A_ij.H``) with
  ``A.H.H is A``, and ``H.apply`` matches ``rapply``.
* Non-Euclidean (weighted) metrics satisfy the adjoint identity
  ``<A x, y>_cod == <x, A* y>_dom``.
* Batched ``vapply`` / ``rvapply`` match the leafwise per-row loops.
* Operator algebra: ``A + A``, scalar ``c * A``, and the normal operator
  ``A.H @ A``.
* Construction rejects non-rectangular layouts, non-LinOp blocks, mismatched
  row codomains / column domains, and blocks with a divergent check policy.
"""
from __future__ import annotations

import numpy as np
import pytest

import spacecore as sc
from spacecore.linop import BlockMatrixLinOp
from tests._helpers import to_numpy


def _weighted_space(weights, ctx):
    return sc.DenseCoordinateSpace(
        tuple(np.asarray(weights).shape), ctx, sc.WeightedInnerProduct(ctx.asarray(weights))
    )


def _blocks(ctx, *, weighted=False):
    make = _weighted_space if weighted else lambda shape, c: sc.DenseCoordinateSpace(shape, c)
    if weighted:
        x0, x1 = make([2.0, 5.0], ctx), make([3.0], ctx)
        y0, y1 = make([7.0], ctx), make([11.0, 13.0], ctx)
    else:
        x0, x1 = make((2,), ctx), make((1,), ctx)
        y0, y1 = make((1,), ctx), make((2,), ctx)
    return (
        (
            sc.DenseLinOp(ctx.asarray([[1.0, 2.0]]), x0, y0, ctx),
            sc.DenseLinOp(ctx.asarray([[4.0]]), x1, y0, ctx),
        ),
        (
            sc.DenseLinOp(ctx.asarray([[1.0, 0.0], [0.0, 2.0]]), x0, y1, ctx),
            sc.DenseLinOp(ctx.asarray([[3.0], [-1.0]]), x1, y1, ctx),
        ),
    )


def _assert_tuple_allclose(element, expected):
    actual = element.value
    assert isinstance(actual, tuple)
    assert len(actual) == len(expected)
    for actual_leaf, expected_leaf in zip(actual, expected):
        np.testing.assert_allclose(to_numpy(actual_leaf), expected_leaf)


# ===========================================================================
# apply / rapply inference and structural adjoint
# ===========================================================================
class TestApplyRapplyAdjoint:
    def test_apply_rapply_inference_and_structural_adjoint(self, numpy_ctx):
        op = sc.BlockMatrixLinOp(_blocks(numpy_ctx))
        x = op.domain.element((numpy_ctx.asarray([1.0, 2.0]), numpy_ctx.asarray([3.0])))
        y = op.codomain.element((numpy_ctx.asarray([2.0]), numpy_ctx.asarray([1.0, -2.0])))

        assert BlockMatrixLinOp is sc.BlockMatrixLinOp
        assert op.domain.arity == 2
        assert op.codomain.arity == 2
        _assert_tuple_allclose(op.apply(x), ([17.0], [10.0, 1.0]))
        _assert_tuple_allclose(op.rapply(y), ([3.0, 0.0], [13.0]))
        assert isinstance(op.H, sc.BlockMatrixLinOp)
        assert op.H.H is op
        _assert_tuple_allclose(op.H.apply(y), ([3.0, 0.0], [13.0]))


# ===========================================================================
# Non-Euclidean metric adjoint identity
# ===========================================================================
class TestMetricAdjoint:
    def test_non_euclidean_metric_adjoint_identity(self, numpy_ctx):
        op = sc.BlockMatrixLinOp(_blocks(numpy_ctx, weighted=True))
        x = op.domain.element((numpy_ctx.asarray([1.0, -2.0]), numpy_ctx.asarray([3.0])))
        y = op.codomain.element((numpy_ctx.asarray([0.5]), numpy_ctx.asarray([2.0, -1.0])))

        np.testing.assert_allclose(
            to_numpy(op.codomain.inner(op.apply(x), y)),
            to_numpy(op.domain.inner(x, op.rapply(y))),
        )


# ===========================================================================
# Batched apply / rapply and operator algebra
# ===========================================================================
class TestBatchingAndAlgebra:
    def test_batched_apply_rapply_and_algebra(self, numpy_ctx):
        op = sc.BlockMatrixLinOp(_blocks(numpy_ctx))
        xs = (
            numpy_ctx.asarray([[1.0, 2.0], [3.0, 4.0]]),
            numpy_ctx.asarray([[3.0], [-1.0]]),
        )
        ys = (
            numpy_ctx.asarray([[2.0], [-1.0]]),
            numpy_ctx.asarray([[1.0, -2.0], [3.0, 4.0]]),
        )

        x = tuple(op.domain.element(row) for row in zip(*xs))
        y = tuple(op.codomain.element(row) for row in zip(*ys))
        expected_y = tuple(np.stack(col) for col in zip(*(op.apply(row).value for row in x)))
        expected_x = tuple(np.stack(col) for col in zip(*(op.rapply(row).value for row in y)))
        _assert_tuple_allclose(op.vapply(op.domain.stacked(2).element(xs)), expected_y)
        _assert_tuple_allclose(op.rvapply(op.codomain.stacked(2).element(ys)), expected_x)

        _assert_tuple_allclose((op + op).apply(x[0]), ([34.0], [20.0, 2.0]))
        _assert_tuple_allclose((0.5 * op).apply(x[0]), ([8.5], [5.0, 0.5]))
        normal = op.H @ op
        _assert_tuple_allclose(normal.apply(x[0]), op.rapply(op.apply(x[0])).value)


# ===========================================================================
# Block-layout and context validation
# ===========================================================================
class TestValidation:
    def test_rejects_invalid_block_layouts_and_contexts(self, numpy_ctx):
        rows = _blocks(numpy_ctx)
        with pytest.raises(ValueError, match="rectangular"):
            sc.BlockMatrixLinOp((rows[0], rows[1][:1]))
        with pytest.raises(TypeError, match="every block"):
            sc.BlockMatrixLinOp(((rows[0][0], object()),))

        wrong_cod = sc.DenseCoordinateSpace((2,), numpy_ctx)
        incompatible_row = sc.IdentityLinOp(wrong_cod)
        with pytest.raises(ValueError, match="row 0"):
            sc.BlockMatrixLinOp(((rows[0][0], incompatible_row),))

        wrong_dom = sc.DenseCoordinateSpace((2,), numpy_ctx)
        incompatible_column = sc.DenseLinOp(
            numpy_ctx.asarray([[1.0, 0.0], [0.0, 1.0]]), wrong_dom, rows[1][0].codomain, numpy_ctx
        )
        with pytest.raises(ValueError, match="column 1"):
            sc.BlockMatrixLinOp((rows[0], (rows[1][0], incompatible_column)))

        other_space = sc.DenseCoordinateSpace((1,), numpy_ctx, check_level="cheap")
        with pytest.raises(ValueError, match="check policy"):
            sc.BlockMatrixLinOp(((rows[0][0], sc.IdentityLinOp(other_space)),))


@pytest.mark.regression("block-tree-endpoints")
@pytest.mark.covers(
    "BlockMatrixLinOp.stack",
    "BlockMatrixLinOp.apply",
    "BlockMatrixLinOp.vapply",
    "BlockMatrixLinOp.H",
)
def test_blocks_act_on_tree_valued_arguments(numpy_ctx):
    X = sc.DenseCoordinateSpace((2,), numpy_ctx)
    T = sc.TreeSpace.from_template({"a": 0, "b": 0}, (X, X), ctx=numpy_ctx)
    identity = sc.IdentityLinOp(T)
    A = sc.BlockMatrixLinOp.stack((identity, 2 * identity))
    x = {"a": np.array([1., 2.]), "b": np.array([3., 4.])}
    xs = {key: np.stack([v, -v]) for key, v in x.items()}
    batch = T.stacked(2).element(xs)
    for arg, forward, adjoint in [(T.element(x), A.apply, A.H.apply), (batch, A.vapply, A.H.vapply)]:
        y = forward(arg)
        normal = adjoint(y)
        assert normal.space == arg.space
        left, right = y.value
        for key in x:
            np.testing.assert_allclose(left[key], arg.value[key])
            np.testing.assert_allclose(right[key], 2 * arg.value[key])
            np.testing.assert_allclose(normal.value[key], 5 * arg.value[key])
    zero = (0 * identity).vapply(batch).value
    assert zero.keys() == xs.keys()
    for key in xs:
        np.testing.assert_array_equal(zero[key], np.zeros_like(xs[key]))


@pytest.mark.covers("TreeLinOp.from_operators", "BlockDiagonalLinOp.from_operators", "BlockMatrixLinOp.from_operators",
                   "TreeLinOp.to_dense", "TreeLinOp.to_matrix", "BlockDiagonalLinOp.to_dense",
                   "BlockDiagonalLinOp.to_matrix", "BlockMatrixLinOp.to_dense", "BlockMatrixLinOp.to_matrix",
                   "TreeLinOp.is_hermitian", "BlockMatrixLinOp.is_hermitian", "BlockDiagonalLinOp.is_hermitian")
def test_block_factories_and_materializations_against_independent_blocks(numpy_ctx):
    X = sc.DenseCoordinateSpace((2,), numpy_ctx)
    one = sc.IdentityLinOp(X)
    diag = sc.DiagonalLinOp(numpy_ctx.asarray([2., 3.]), X)
    matrix = np.diag([2., 3.])
    diagonal = sc.BlockDiagonalLinOp.from_operators((one, diag))
    row = sc.BlockMatrixLinOp.from_operators((one, diag))
    square = sc.BlockMatrixLinOp(((one, diag), (diag.H, one)))
    identity = np.eye(2)
    for op, expected in (
        (diagonal, np.diag([1., 1., 2., 3.])), (row, np.hstack((identity, matrix))),
        (square, np.block([[identity, matrix], [matrix, identity]])),
    ):
        np.testing.assert_allclose(op.to_matrix(), expected)
        np.testing.assert_allclose(op.to_dense().reshape(expected.shape), expected)
    assert diagonal.is_hermitian() in (True, None)
    assert row.is_hermitian() is None and square.is_hermitian() is True


@pytest.mark.regression("stacked-bound-tree-block")
@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("diagonal", [True, False], ids=["diagonal", "matrix"])
def test_bound_rectangular_batch_belongs_to_target_stack(backend, diagonal):
    if backend == "numpy":
        ctx, compile_ = sc.Context(sc.NumpyOps(), np.float64), None
    else:
        from tests.test_compile import _backend
        ctx, compile_ = _backend(backend)

    with sc.use_check_level("none"):
        blocks = _blocks(ctx, weighted=True)
        A = (sc.BlockDiagonalLinOp((blocks[0][0], blocks[1][1]))
             if diagonal else sc.BlockMatrixLinOp(blocks))
        source, target = A.domain.stacked(3), A.codomain.stacked(3)

    def sample(space):
        return tuple(ctx.asarray(np.arange(3 * leaf.size).reshape((3,) + leaf.shape) + 1)
                     for leaf in space.leaf_spaces)

    xs, ys = sample(A.domain), sample(A.codomain)
    def apply_blocks(x, y):
        return A.vapply(x), A.rvapply(y)

    forward = [A.apply(A.domain.element(row)).value for row in zip(*xs)]
    adjoint = [A.rapply(A.codomain.element(row)).value for row in zip(*ys)]
    for run in (apply_blocks,) if compile_ is None else (apply_blocks, compile_(apply_blocks)):
        x_image, y_image = run(source.element(xs), target.element(ys))
        for result, owner, reference in ((x_image, target, forward), (y_image, source, adjoint)):
            assert isinstance(result, sc.Element) and result.space == owner
            for j, leaf in enumerate(result.value):
                np.testing.assert_allclose(to_numpy(leaf), np.stack([to_numpy(row[j]) for row in reference]),
                                           rtol=1e-5, atol=1e-6)


@pytest.mark.regression("tree-block-inconsistent-copy-count")
def test_checked_tree_block_rejects_mismatched_copy_axes(numpy_ctx):
    with sc.use_check_level("standard"):
        leaf = sc.DenseCoordinateSpace((2,), numpy_ctx)
        identity = sc.IdentityLinOp(leaf)
        A = sc.BlockDiagonalLinOp((identity, identity))
        row = sc.BlockMatrixLinOp.from_operators((identity, identity))
        stack = A.domain.stacked(3)
        mixed_stack = sc.TreeSpace.from_leaf_spaces((leaf.stacked(3), leaf.stacked(1)))

    mixed = (np.ones((3, 2)), np.ones((1, 2)))
    for block in (mixed, mixed_stack.element(mixed)):
        # A sum would otherwise broadcast the singleton and hide the mismatch.
        for action in (A.vapply, A.rvapply, row.vapply, row.H.rvapply):
            with pytest.raises(sc.SpaceValidationError):
                action(block)
    # The factory checks membership, so a block with the wrong copy count is never built.
    with pytest.raises(sc.SpaceValidationError):
        stack.element((mixed[1], mixed[1]))

    valid = (np.ones((3, 2)), np.zeros((3, 2)))
    assert A.vapply(stack.element(valid)).space == stack


def test_singleton_product_and_single_endpoint_have_different_owners(numpy_ctx):
    X = sc.DenseCoordinateSpace((2,), numpy_ctx)
    one = sc.IdentityLinOp(X)
    product = sc.BlockDiagonalLinOp((one,))
    single = sc.BlockMatrixLinOp(((one,),))
    data = numpy_ctx.asarray([1., -2.])
    x = X.element(data)
    z = product.domain.element((data,))
    assert product.domain != X and single.domain == X
    assert product.apply(z).space == product.codomain
    np.testing.assert_array_equal(product.apply(z).value[0], data)
    np.testing.assert_array_equal(single.apply(x).value, data)
    with pytest.raises(sc.SpaceValidationError):
        product.apply(x)
    with pytest.raises(sc.SpaceValidationError):
        single.apply(z)
