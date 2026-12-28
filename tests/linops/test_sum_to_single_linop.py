"""Tests for a one-row :class:`spacecore.BlockMatrixLinOp`, ``(x_1, ..., x_k) -> sum_j A_j x_j``.

Checklist item 18:

* ``dom = TreeSpace`` (per-component); ``cod = single`` (shared).
* ``apply(x)`` sums component actions: ``Σ_i parts[i].apply(x[i])``.
* ``rapply(y)`` splits adjoint across the tree leaves.
* Batched ``vapply`` / ``rvapply`` preserve the same shape semantics.
* The adjoint preserves the named tuple layout of the domain.
* Weighted/Euclidean adjoint dot-test ``<Ax, y>_cod == <x, A^H y>_dom``.
* ``vapply`` accumulates via the shared-codomain ``add_batch`` helper.
* Wrong-tuple-layout batched inputs are rejected.
* Constructor rejects empty parts (TreeLinOp base contract).
* JAX pytree round-trip preserves the layout; jit-compiled apply/rapply.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pytest

import spacecore as sc

from tests._helpers import has_jax, jax_real_dtype, to_numpy


class _State(NamedTuple):
    a: object
    b: object


def _dense(ctx, matrix, dom, cod):
    return sc.DenseLinOp(ctx.asarray(matrix), dom, cod, ctx)


def _weighted_space(weights, ctx):
    return sc.DenseCoordinateSpace(
        tuple(np.asarray(weights).shape),
        ctx,
        geometry=sc.WeightedInnerProduct(ctx.asarray(weights)),
    )


def _sum_parts(ctx):
    X1 = sc.DenseCoordinateSpace((2,), ctx)
    X2 = sc.DenseCoordinateSpace((3,), ctx)
    Y = sc.DenseCoordinateSpace((2,), ctx)
    A1 = _dense(ctx, [[1.0, 2.0], [3.0, 4.0]], X1, Y)
    A2 = _dense(ctx, [[5.0, 6.0, 7.0], [8.0, 9.0, 10.0]], X2, Y)
    return A1, A2


# ===========================================================================
# Construction validation
# ===========================================================================
class TestConstruction:
    def test_from_empty_operators_raises(self):
        with pytest.raises(ValueError):
            sc.BlockMatrixLinOp.from_operators(())

    def test_from_operators_builds_tree_domain(self, numpy_ctx):
        A1, A2 = _sum_parts(numpy_ctx)
        op = sc.BlockMatrixLinOp.from_operators((A1, A2))
        assert isinstance(op.domain, sc.TreeSpace)
        assert op.domain.arity == 2
        assert op.codomain == A1.codomain


# ===========================================================================
# apply: sums per-component actions
# ===========================================================================
class TestApply:
    def test_apply_sums_components(self, numpy_ctx):
        A1, A2 = _sum_parts(numpy_ctx)
        op = sc.BlockMatrixLinOp.from_operators((A1, A2))
        data = (numpy_ctx.asarray([10.0, 20.0]), numpy_ctx.asarray([1.0, 2.0, 3.0]))
        y = op.apply(op.domain.element(data))
        assert y.space == op.codomain
        # A1 [10, 20] + A2 [1, 2, 3] = [50, 110] + [38, 56] = [88, 166]
        np.testing.assert_allclose(to_numpy(y.value), [88.0, 166.0])


# ===========================================================================
# rapply: splits adjoint across the tree
# ===========================================================================
class TestRapply:
    def test_rapply_splits_to_tree_components(self, numpy_ctx):
        A1, A2 = _sum_parts(numpy_ctx)
        op = sc.BlockMatrixLinOp.from_operators((A1, A2))
        x = op.rapply(op.codomain.element(numpy_ctx.asarray([2.0, -1.0])))
        # A1^T [2, -1] = [2-3, 4-4] = [-1, 0]; A2^T [2, -1] = [10-8, 12-9, 14-10] = [2, 3, 4]
        np.testing.assert_allclose(to_numpy(x.value[0]), [-1.0, 0.0])
        np.testing.assert_allclose(to_numpy(x.value[1]), [2.0, 3.0, 4.0])


# ===========================================================================
# Batched vapply / rvapply
# ===========================================================================
class TestBatched:
    def test_vapply_matches_per_element_loop(self, numpy_ctx):
        A1, A2 = _sum_parts(numpy_ctx)
        op = sc.BlockMatrixLinOp.from_operators((A1, A2))
        xs = (
            numpy_ctx.asarray([[10.0, 20.0], [1.0, -1.0]]),
            numpy_ctx.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
        )
        ys = op.vapply(op.domain.stacked(2).element(xs))
        assert ys.space == op.codomain.stacked(2)
        for i in range(2):
            ref = op.apply(op.domain.element((xs[0][i], xs[1][i])))
            np.testing.assert_allclose(to_numpy(ys.value)[i], to_numpy(ref.value))

    def test_vapply_uses_shared_codomain_add_batch(self, numpy_ctx):
        # Folded from tests/linops/test_tree_linop_batching.py
        # (test_tree_linops_use_space_add_batch_for_accumulation).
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
        shared = CountingVectorSpace((2,), numpy_ctx, counter)
        dom1 = sc.DenseCoordinateSpace((1,), numpy_ctx)
        dom2 = sc.DenseCoordinateSpace((1,), numpy_ctx)
        B1 = _dense(numpy_ctx, [[1.0], [2.0]], dom1, shared)
        B2 = _dense(numpy_ctx, [[3.0], [-1.0]], dom2, shared)
        op = sc.BlockMatrixLinOp.from_operators((B1, B2))
        xs = (numpy_ctx.asarray([[1.0], [2.0]]), numpy_ctx.asarray([[3.0], [4.0]]))

        op.vapply(op.domain.stacked(2).element(xs))
        assert counter["calls"] == 1

    def test_wrong_tuple_layout_is_rejected(self, numpy_ctx):
        # Folded from tests/linops/test_tree_linop_batching.py
        # (test_tree_linop_batch_checks_reject_wrong_tuple_layout), adapted to
        # the sum-to-single domain product structure.
        A1, A2 = _sum_parts(numpy_ctx)
        op = sc.BlockMatrixLinOp.from_operators((A1, A2))
        batch = op.domain.stacked(2)
        left = numpy_ctx.asarray([[10.0, 20.0], [1.0, -1.0]])
        with pytest.raises(sc.SpaceValidationError):
            batch.element((left,))
        with pytest.raises(sc.SpaceValidationError, match="shape"):
            batch.element((left, numpy_ctx.asarray([[1.0, 2.0], [3.0, 4.0]])))


# ===========================================================================
# Adjoint identity (weighted / Euclidean dot-test)
# ===========================================================================
class TestAdjointIdentity:
    def test_euclidean_adjoint_identity(self, numpy_ctx):
        # Folded from tests/linops/test_tree_structure.py adjoint flow.
        A1, A2 = _sum_parts(numpy_ctx)
        op = sc.BlockMatrixLinOp.from_operators((A1, A2))
        x = op.domain.element((numpy_ctx.asarray([0.25, -1.5]), numpy_ctx.asarray([2.0, -0.5, 1.25])))
        y = op.codomain.element(numpy_ctx.asarray([1.0, -2.0]))
        lhs = op.codomain.inner(op.apply(x), y)
        rhs = op.domain.inner(x, op.rapply(y))
        np.testing.assert_allclose(to_numpy(lhs), to_numpy(rhs), rtol=1e-6, atol=1e-6)

    def test_weighted_adjoint_identity(self, numpy_ctx):
        # Folded from tests/linops/test_tree_linop_batching.py
        # (test_sum_to_single_adjoint_identity_and_batched_vapply_with_weighted_space).
        dom1 = _weighted_space([2.0, 5.0], numpy_ctx)
        dom2 = _weighted_space([3.0], numpy_ctx)
        cod = _weighted_space([7.0, 11.0], numpy_ctx)
        A1 = _dense(numpy_ctx, [[1.0, 2.0], [3.0, -1.0]], dom1, cod)
        A2 = _dense(numpy_ctx, [[0.5], [4.0]], dom2, cod)
        op = sc.BlockMatrixLinOp.from_operators((A1, A2))
        x = op.domain.element((numpy_ctx.asarray([1.0, -2.0]), numpy_ctx.asarray([3.0])))
        y = op.codomain.element(numpy_ctx.asarray([0.5, 3.0]))
        lhs = op.codomain.inner(op.apply(x), y)
        rhs = op.domain.inner(x, op.rapply(y))
        np.testing.assert_allclose(to_numpy(lhs), to_numpy(rhs), rtol=1e-6, atol=1e-6)

    def test_weighted_batched_vapply_matches_loop(self, numpy_ctx):
        # Folded from tests/linops/test_tree_linop_batching.py
        # (test_sum_to_single_adjoint_identity_and_batched_vapply_with_weighted_space).
        dom1 = _weighted_space([2.0, 5.0], numpy_ctx)
        dom2 = _weighted_space([3.0], numpy_ctx)
        cod = _weighted_space([7.0, 11.0], numpy_ctx)
        A1 = _dense(numpy_ctx, [[1.0, 2.0], [3.0, -1.0]], dom1, cod)
        A2 = _dense(numpy_ctx, [[0.5], [4.0]], dom2, cod)
        op = sc.BlockMatrixLinOp.from_operators((A1, A2))
        xs = (
            numpy_ctx.asarray([[1.0, -2.0], [0.5, 4.0]]),
            numpy_ctx.asarray([[3.0], [-1.0]]),
        )
        rows = [op.apply(op.domain.element(row)).value for row in zip(*xs)]
        result = op.vapply(op.domain.stacked(2).element(xs))
        assert result.space == op.codomain.stacked(2)
        np.testing.assert_allclose(to_numpy(result.value), np.stack(rows))


# ===========================================================================
# Structured (NamedTuple) tree domain: the row container is the domain tree
# ===========================================================================
class TestStructuredTree:
    def test_structured_domain_round_trips_through_adjoint(self, numpy_ctx):
        # Folded from tests/linops/test_tree_structure.py
        # (test_sum_to_single_accepts_structured_domain_and_returns_it_for_adjoint).
        A1, A2 = _sum_parts(numpy_ctx)
        op = sc.BlockMatrixLinOp((_State(A1, A2),))

        x = _State(numpy_ctx.asarray([10.0, 20.0]), numpy_ctx.asarray([1.0, 2.0, 3.0]))
        y = op.apply(op.domain.element(x))
        np.testing.assert_allclose(to_numpy(y.value), [88.0, 166.0])

        xr = op.rapply(op.codomain.element(numpy_ctx.asarray([2.0, -1.0]))).value
        assert isinstance(xr, _State)
        np.testing.assert_allclose(to_numpy(xr.a), [-1.0, 0.0])
        np.testing.assert_allclose(to_numpy(xr.b), [2.0, 3.0, 4.0])

        adj = op.H.apply(y).value
        assert isinstance(adj, _State)
        np.testing.assert_allclose(to_numpy(adj.a), [586.0, 840.0])
        np.testing.assert_allclose(to_numpy(adj.b), [1768.0, 2022.0, 2276.0])

    def test_structured_batched_paths_preserve_namedtuple(self, numpy_ctx):
        # Folded from tests/linops/test_tree_structure.py
        # (test_tree_linop_batch_paths_use_tree_of_batched_leaves, sum part).
        A1, A2 = _sum_parts(numpy_ctx)
        op = sc.BlockMatrixLinOp((_State(A1, A2),))

        xb = _State(
            numpy_ctx.asarray([[10.0, 20.0], [1.0, 2.0]]),
            numpy_ctx.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
        )
        np.testing.assert_allclose(
            to_numpy(op.vapply(op.domain.stacked(2).element(xb)).value), [[88.0, 166.0], [97.0, 148.0]]
        )

        yb = op.codomain.stacked(2).element(numpy_ctx.asarray([[2.0, -1.0], [1.0, 2.0]]))
        xr = op.rvapply(yb).value
        assert isinstance(xr, _State)
        np.testing.assert_allclose(to_numpy(xr.a), [[-1.0, 0.0], [7.0, 10.0]])
        np.testing.assert_allclose(to_numpy(xr.b), [[2.0, 3.0, 4.0], [21.0, 24.0, 27.0]])


# ===========================================================================
# JAX pytree round-trip + jit
# ===========================================================================
class TestPytree:
    def test_round_trip(self, numpy_ctx):
        A1, A2 = _sum_parts(numpy_ctx)
        op = sc.BlockMatrixLinOp.from_operators((A1, A2))
        children, aux = op.tree_flatten()
        rebuilt = type(op).tree_unflatten(aux, children)
        assert rebuilt == op


@pytest.mark.skipif(not has_jax(), reason="jax is not installed")
class TestJit:
    def test_jit_apply_and_rapply(self):
        # Folded from tests/linops/test_linop_jit.py (test_product_linops_jit_compile).
        import jax

        ctx = sc.Context(sc.JaxOps(), dtype=jax_real_dtype())
        with sc.use_check_level("none"):
            X = sc.DenseCoordinateSpace((2,), ctx)
            Y = sc.DenseCoordinateSpace((2,), ctx)
            A1 = _dense(ctx, [[1.0, 2.0], [3.0, 4.0]], X, Y)
        op = sc.BlockMatrixLinOp.from_operators((A1, A1))
        assert op.check_level == "none"
        x = ctx.asarray([7.0, 8.0])

        sum_apply = jax.jit(lambda Aop, z: Aop.apply(z))
        sum_rapply = jax.jit(lambda Aop, z: Aop.rapply(z))

        y = sum_apply(op, op.domain.element((x, x)))
        np.testing.assert_allclose(to_numpy(y.value), [46.0, 106.0])
        yr = sum_rapply(op, op.codomain.element(ctx.asarray([1.0, -1.0])))
        assert y.space == op.codomain and yr.space == op.domain
        np.testing.assert_allclose(to_numpy(yr.value[0]), [-2.0, -2.0])
        np.testing.assert_allclose(to_numpy(yr.value[1]), [-2.0, -2.0])
