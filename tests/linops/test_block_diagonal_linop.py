"""Tests for :class:`spacecore.BlockDiagonalLinOp` — direct-product blocks.

Checklist section 6:

* ``BlockDiagonalLinOp(blocks)`` infers matching ``TreeSpace`` domain/codomain
  with a shared treedef and preserves the block tree structure under ``apply``.
* NamedTuple layouts round-trip through ``apply``, ``rapply`` and ``H``.
* ``from_operators`` keeps a tuple default as a tuple element structure.
* Non-Euclidean (weighted) metrics satisfy ``<A x, y>_cod == <x, A* y>_dom``;
  ``H`` is a structural adjoint with ``A.H.H is A`` and ``H.apply == rapply``.
* Batched ``vapply`` / ``rvapply`` match leafwise loops for two and three
  components, preserve NamedTuple structure, and dispatch through the owning
  space's ``add_batch``.
* Operator algebra: ``A + A``, scalar ``c * A``, and ``A @ A``.
* Construction rejects empty leaf tuples and non-LinOp blocks; batch checks
  reject a wrong tuple layout (bad structure or trailing shape); blocks with a
  divergent check policy are rejected.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pytest

import spacecore as sc
from tests._helpers import jax_real_dtype, to_numpy


class State(NamedTuple):
    a: object
    b: object


def _ctx(kind: str):
    if kind == "jax":
        pytest.importorskip("jax")
        return sc.Context(sc.JaxOps(), dtype=jax_real_dtype())
    return sc.Context(sc.NumpyOps(), dtype=np.float64)


def _weighted_space(weights, ctx):
    return sc.DenseCoordinateSpace(
        tuple(np.asarray(weights).shape), ctx, sc.WeightedInnerProduct(ctx.asarray(weights))
    )


def _assert_tree_allclose(actual, expected):
    if isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            _assert_tree_allclose(actual[key], expected[key])
    elif isinstance(actual, tuple):
        assert len(actual) == len(expected)
        for actual_leaf, expected_leaf in zip(actual, expected):
            _assert_tree_allclose(actual_leaf, expected_leaf)
    else:
        np.testing.assert_allclose(to_numpy(actual), expected)


def _assert_allclose(actual, expected):
    np.testing.assert_allclose(to_numpy(actual), expected, rtol=1e-7, atol=1e-7)


def _assert_state_allclose(element, expected_a, expected_b):
    actual = element.value
    assert isinstance(actual, State)
    _assert_allclose(actual.a, expected_a)
    _assert_allclose(actual.b, expected_b)


def _block_parts(ctx):
    x1 = sc.DenseCoordinateSpace((2,), ctx)
    x2 = sc.DenseCoordinateSpace((3,), ctx)
    y1 = sc.DenseCoordinateSpace((2,), ctx)
    y2 = sc.DenseCoordinateSpace((1,), ctx)
    return (
        sc.DenseLinOp(ctx.asarray([[1.0, 2.0], [3.0, 4.0]]), x1, y1, ctx),
        sc.DenseLinOp(ctx.asarray([[5.0, 6.0, 7.0]]), x2, y2, ctx),
    )


def _assert_vapply_loop(op, xs):
    rows = [op.apply(op.domain.element(row)).value for row in zip(*xs)]
    result = op.vapply(op.domain.stacked(len(rows)).element(xs))
    assert result.space == op.codomain.stacked(len(rows))
    _assert_tree_allclose(result.value, tuple(np.stack(col) for col in zip(*rows)))


def _assert_rvapply_loop(op, ys):
    rows = [op.rapply(op.codomain.element(row)).value for row in zip(*ys)]
    result = op.rvapply(op.codomain.stacked(len(rows)).element(ys))
    assert result.space == op.domain.stacked(len(rows))
    _assert_tree_allclose(result.value, tuple(np.stack(col) for col in zip(*rows)))


# ===========================================================================
# TreeSpace inference and block-tree structure preservation
# ===========================================================================
class TestInferenceAndStructure:
    def test_infers_tree_spaces_and_preserves_block_tree_structure(self, numpy_ctx):
        x0 = sc.DenseCoordinateSpace((2,), numpy_ctx)
        x1 = sc.DenseCoordinateSpace((1,), numpy_ctx)
        y0 = sc.DenseCoordinateSpace((1,), numpy_ctx)
        y1 = sc.DenseCoordinateSpace((2,), numpy_ctx)
        blocks = {
            "left": sc.DenseLinOp(numpy_ctx.asarray([[1.0, 2.0]]), x0, y0, numpy_ctx),
            "right": sc.DenseLinOp(numpy_ctx.asarray([[3.0], [-1.0]]), x1, y1, numpy_ctx),
        }

        op = sc.BlockDiagonalLinOp(blocks)

        assert isinstance(op.domain, sc.TreeSpace)
        assert isinstance(op.codomain, sc.TreeSpace)
        assert op.domain.treedef == op.codomain.treedef
        x = op.domain.element({"left": numpy_ctx.asarray([2.0, 4.0]), "right": numpy_ctx.asarray([5.0])})
        result = op.apply(x)
        assert result.space == op.codomain
        _assert_tree_allclose(result.value, {"left": [10.0], "right": [15.0, -5.0]})

    def test_tuple_default_remains_tuple(self, numpy_ctx):
        # Folded from tests/linops/test_tree_structure.py.
        op = sc.BlockDiagonalLinOp.from_operators(_block_parts(numpy_ctx))

        data = (numpy_ctx.asarray([10.0, 20.0]), numpy_ctx.asarray([1.0, 2.0, 3.0]))
        y = op.apply(op.domain.element(data)).value
        assert isinstance(y, tuple)
        _assert_allclose(y[0], [50.0, 110.0])
        _assert_allclose(y[1], [38.0])

        data = (numpy_ctx.asarray([2.0, -1.0]), numpy_ctx.asarray([3.0]))
        x = op.rapply(op.codomain.element(data)).value
        assert isinstance(x, tuple)
        _assert_allclose(x[0], [-1.0, 0.0])
        _assert_allclose(x[1], [15.0, 18.0, 21.0])


# ===========================================================================
# Structured-tree (NamedTuple) layouts: the block tree is the element structure
# ===========================================================================
class TestStructuredTreeLayout:
    @pytest.mark.parametrize("kind", ["numpy", "jax"])
    def test_accepts_and_returns_structured_tree_elements(self, kind):
        # Folded from tests/linops/test_tree_structure.py.
        ctx = _ctx(kind)
        parts = _block_parts(ctx)
        op = sc.BlockDiagonalLinOp(State(parts[0], parts[1]), ctx)

        x = State(ctx.asarray([10.0, 20.0]), ctx.asarray([1.0, 2.0, 3.0]))
        y = op.apply(op.domain.element(x))
        _assert_state_allclose(y, [50.0, 110.0], [38.0])

        xr = op.rapply(op.codomain.element(State(ctx.asarray([2.0, -1.0]), ctx.asarray([3.0]))))
        _assert_state_allclose(xr, [-1.0, 0.0], [15.0, 18.0, 21.0])

        _assert_state_allclose(op.H.apply(y), [380.0, 540.0], [190.0, 228.0, 266.0])

    @pytest.mark.parametrize("kind", ["numpy", "jax"])
    def test_batch_paths_preserve_namedtuple_structure(self, kind):
        # Folded from tests/linops/test_tree_structure.py.
        ctx = _ctx(kind)
        parts = _block_parts(ctx)
        op = sc.BlockDiagonalLinOp(State(parts[0], parts[1]), ctx)

        xb = State(
            ctx.asarray([[10.0, 20.0], [1.0, 2.0]]),
            ctx.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
        )
        _assert_state_allclose(op.vapply(op.domain.stacked(2).element(xb)), [[50.0, 110.0], [5.0, 11.0]], [[38.0], [92.0]])

        yb = State(ctx.asarray([[2.0, -1.0], [1.0, 1.0]]), ctx.asarray([[3.0], [2.0]]))
        _assert_state_allclose(
            op.rvapply(op.codomain.stacked(2).element(yb)),
            [[-1.0, 0.0], [4.0, 6.0]],
            [[15.0, 18.0, 21.0], [10.0, 12.0, 14.0]],
        )


# ===========================================================================
# Metric adjoint and structural double adjoint
# ===========================================================================
class TestMetricAdjoint:
    def test_metric_adjoint_and_structural_double_adjoint(self, numpy_ctx):
        x0 = _weighted_space([2.0, 5.0], numpy_ctx)
        x1 = _weighted_space([3.0], numpy_ctx)
        y0 = _weighted_space([7.0], numpy_ctx)
        y1 = _weighted_space([11.0, 13.0], numpy_ctx)
        blocks = (
            sc.DenseLinOp(numpy_ctx.asarray([[1.0, 2.0]]), x0, y0, numpy_ctx),
            sc.DenseLinOp(numpy_ctx.asarray([[3.0], [-1.0]]), x1, y1, numpy_ctx),
        )
        op = sc.BlockDiagonalLinOp(blocks)
        x = op.domain.element((numpy_ctx.asarray([2.0, -1.0]), numpy_ctx.asarray([4.0])))
        y = op.codomain.element((numpy_ctx.asarray([3.0]), numpy_ctx.asarray([1.0, -2.0])))

        np.testing.assert_allclose(
            to_numpy(op.codomain.inner(op.apply(x), y)),
            to_numpy(op.domain.inner(x, op.rapply(y))),
        )
        assert isinstance(op.H, sc.BlockDiagonalLinOp)
        assert op.H.H is op
        _assert_tree_allclose(op.H.apply(y).value, op.rapply(y).value)


# ===========================================================================
# Batched apply / rapply match leafwise loops; add_batch dispatch
# ===========================================================================
class TestBatching:
    def test_batched_apply_and_rapply_match_leafwise_loops(self, numpy_ctx):
        x0 = sc.DenseCoordinateSpace((2,), numpy_ctx)
        x1 = sc.DenseCoordinateSpace((1,), numpy_ctx)
        y0 = sc.DenseCoordinateSpace((1,), numpy_ctx)
        y1 = sc.DenseCoordinateSpace((2,), numpy_ctx)
        op = sc.BlockDiagonalLinOp(
            (
                sc.DenseLinOp(numpy_ctx.asarray([[1.0, 2.0]]), x0, y0, numpy_ctx),
                sc.DenseLinOp(numpy_ctx.asarray([[3.0], [-1.0]]), x1, y1, numpy_ctx),
            )
        )
        xs = (
            numpy_ctx.asarray([[1.0, 2.0], [3.0, 4.0]]),
            numpy_ctx.asarray([[5.0], [6.0]]),
        )
        ys = (
            numpy_ctx.asarray([[2.0], [-1.0]]),
            numpy_ctx.asarray([[3.0, 4.0], [5.0, 6.0]]),
        )

        _assert_vapply_loop(op, xs)
        _assert_rvapply_loop(op, ys)

    def test_vapply_and_rvapply_match_loops_for_two_and_three_components(self, numpy_ctx):
        # Folded from tests/linops/test_tree_linop_batching.py.
        x1, x2, x3 = (
            sc.DenseCoordinateSpace((2,), numpy_ctx),
            sc.DenseCoordinateSpace((1,), numpy_ctx),
            sc.DenseCoordinateSpace((2,), numpy_ctx),
        )
        y1, y2, y3 = (
            sc.DenseCoordinateSpace((1,), numpy_ctx),
            sc.DenseCoordinateSpace((2,), numpy_ctx),
            sc.DenseCoordinateSpace((2,), numpy_ctx),
        )
        parts = (
            sc.DenseLinOp(numpy_ctx.asarray([[1.0, 2.0]]), x1, y1, numpy_ctx),
            sc.DenseLinOp(numpy_ctx.asarray([[3.0], [-1.0]]), x2, y2, numpy_ctx),
            sc.DenseLinOp(numpy_ctx.asarray([[2.0, 0.0], [0.5, 4.0]]), x3, y3, numpy_ctx),
        )

        op2 = sc.BlockDiagonalLinOp.from_operators(parts[:2])
        xs2 = (
            numpy_ctx.asarray([[1.0, 2.0], [-1.0, 0.5]]),
            numpy_ctx.asarray([[3.0], [4.0]]),
        )
        ys2 = (
            numpy_ctx.asarray([[5.0], [-2.0]]),
            numpy_ctx.asarray([[1.0, 2.0], [0.5, -1.0]]),
        )
        _assert_vapply_loop(op2, xs2)
        _assert_rvapply_loop(op2, ys2)

        op3 = sc.BlockDiagonalLinOp.from_operators(parts)
        xs3 = xs2 + (numpy_ctx.asarray([[2.0, -3.0], [0.25, 1.5]]),)
        ys3 = ys2 + (numpy_ctx.asarray([[1.0, -1.0], [2.0, 0.5]]),)
        _assert_vapply_loop(op3, xs3)
        _assert_rvapply_loop(op3, ys3)

    def test_rvapply_dispatches_through_space_add_batch(self, numpy_ctx):
        # Folded from tests/linops/test_tree_linop_batching.py: add_batch
        # dispatch via a CountingVectorSpace (exercised on the dual SumToSingle
        # accumulation path that shares BlockDiagonal's tree machinery).
        ctx = numpy_ctx

        class CountingVectorSpace(sc.DenseCoordinateSpace):
            def __init__(self, shape, ctx, counter):
                self.counter = counter
                super().__init__(shape, ctx)

            def _add_batch_core(self, x, y):
                self.counter["calls"] += 1
                return super()._add_batch_core(x, y)

            def _convert(self, new_ctx):
                return CountingVectorSpace(self.shape, new_ctx, self.counter)

        counter = {"calls": 0}
        shared = CountingVectorSpace((2,), ctx, counter)
        dom1, dom2 = sc.DenseCoordinateSpace((1,), ctx), sc.DenseCoordinateSpace((1,), ctx)
        B1 = sc.DenseLinOp(ctx.asarray([[1.0], [2.0]]), dom1, shared, ctx)
        B2 = sc.DenseLinOp(ctx.asarray([[3.0], [-1.0]]), dom2, shared, ctx)
        summed = sc.BlockMatrixLinOp.from_operators((B1, B2))
        xs = (ctx.asarray([[1.0], [2.0]]), ctx.asarray([[3.0], [4.0]]))

        summed.vapply(summed.domain.stacked(2).element(xs))
        assert counter["calls"] == 1


# ===========================================================================
# Operator algebra and block / context validation
# ===========================================================================
class TestAlgebraAndValidation:
    def test_algebra_and_block_validation(self, numpy_ctx):
        x = sc.DenseCoordinateSpace((1,), numpy_ctx)
        block = sc.DenseLinOp(numpy_ctx.asarray([[2.0]]), x, x, numpy_ctx)
        op = sc.BlockDiagonalLinOp((block, block))
        value = op.domain.element((numpy_ctx.asarray([3.0]), numpy_ctx.asarray([4.0])))

        _assert_tree_allclose((op + op).apply(value).value, ([12.0], [16.0]))
        _assert_tree_allclose((3.0 * op).apply(value).value, ([18.0], [24.0]))
        _assert_tree_allclose((op @ op).apply(value).value, ([12.0], [16.0]))

        with pytest.raises(TypeError, match="every block"):
            sc.BlockDiagonalLinOp((block, object()))
        other_x = sc.DenseCoordinateSpace((1,), numpy_ctx, check_level="cheap")
        other = sc.IdentityLinOp(other_x)
        with pytest.raises(ValueError, match="check policy"):
            sc.BlockDiagonalLinOp((block, other))

    def test_from_empty_operators_raises(self):
        """``from_operators(())`` rejects an empty leaf tuple."""
        with pytest.raises(ValueError, match="at least one block"):
            sc.BlockDiagonalLinOp.from_operators(())

    def test_batch_checks_reject_wrong_tuple_layout(self):
        # Folded from tests/linops/test_tree_linop_batching.py.
        ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
        with sc.use_check_level("standard"):
            x1, x2 = sc.DenseCoordinateSpace((2,), ctx), sc.DenseCoordinateSpace((1,), ctx)
            y1, y2 = sc.DenseCoordinateSpace((1,), ctx), sc.DenseCoordinateSpace((2,), ctx)
            A1 = sc.DenseLinOp(ctx.asarray([[1.0, 2.0]]), x1, y1, ctx)
            A2 = sc.DenseLinOp(ctx.asarray([[3.0], [-1.0]]), x2, y2, ctx)
        op = sc.BlockDiagonalLinOp.from_operators((A1, A2))
        assert op.check_level == "standard"

        batch = op.domain.stacked(2)
        left = ctx.asarray([[1.0, 2.0], [-1.0, 0.5]])
        with pytest.raises(sc.SpaceValidationError):
            batch.element((left,))
        with pytest.raises(sc.SpaceValidationError, match="shape"):
            batch.element((left, ctx.asarray([[3.0, 4.0]])))
        with pytest.raises(sc.SpaceValidationError):
            op.vapply((left, ctx.asarray([[3.0], [4.0]])))


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_low_rank_tree_leaf_stays_factored_through_blocks(backend):
    if backend == "numpy":
        ctx, compile_ = _ctx(backend), None
    else:
        from tests.test_compile import _backend
        ctx, compile_ = _backend(backend)

    def double(factors):
        return sc.Factors(factors.U, 2 * factors.d)

    H = sc.HermitianSpace(2, ctx)
    X = sc.DenseCoordinateSpace((2,), ctx)
    matrix = sc.MatrixFreeLinOp(double, double, H, H, ctx)
    op = sc.BlockDiagonalLinOp({"vector": sc.IdentityLinOp(X), "matrix": matrix})

    def apply_blocks(v, U, d):
        x = op.domain.element({"vector": v, "matrix": (U, d)})
        return op.apply(x), op.rapply(x)

    v = ctx.asarray([4., -1.])
    U = ctx.asarray([[1.], [2.]])
    d = ctx.asarray([-3.])
    for run in (apply_blocks,) if compile_ is None else (apply_blocks, compile_(apply_blocks)):
        for y in run(v, U, d):
            assert y.space == op.codomain
            np.testing.assert_array_equal(to_numpy(y.value["vector"]), to_numpy(v))
            factors = y.value["matrix"]
            assert isinstance(factors, sc.Factors)
            np.testing.assert_array_equal(to_numpy(factors.U), to_numpy(U))
            np.testing.assert_array_equal(to_numpy(factors.d), [-6.])

    with pytest.raises(sc.SpaceValidationError, match="matrix"):
        op.domain.element({"vector": v, "matrix": (U, v)})
