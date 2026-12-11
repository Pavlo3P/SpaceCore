"""Tests for ADR-021 Tier-2 ``fuse()`` operator multiplication.

``fuse()`` collapses maximal subtrees of densely-fusible operators into a single
materialized ``DenseLinOp`` (multiplying the matrices), leaving matrix-free and
other non-materializable leaves intact. Because fusing reassociates the
arithmetic (matrix product then apply vs. apply in sequence), correctness is
checked with ``allclose``, not ``array_equal`` (per ADR-021, Tier-2 is not held
to bit-exactness).
"""
from __future__ import annotations

import numpy as np
import pytest

import spacecore as sc
from tests._helpers import to_numpy


def _dense(ctx, dom, cod, array):
    return sc.DenseLinOp(ctx.asarray(array), dom, cod, ctx)


class TestFuseComposed:
    @pytest.mark.parametrize("n", [4, 16, 64])
    def test_dense_composition_fuses_to_single_dense(self, numpy_ctx, n):
        """A @ B of dense operators fuses to one DenseLinOp with the matrix product."""
        rng = np.random.default_rng(n)
        X = sc.DenseCoordinateSpace((n,), numpy_ctx)
        A_mat = rng.standard_normal((n, n))
        B_mat = rng.standard_normal((n, n))
        A = _dense(numpy_ctx, X, X, A_mat)
        B = _dense(numpy_ctx, X, X, B_mat)
        lazy = A @ B
        fused = lazy.fuse()

        assert isinstance(fused, sc.DenseLinOp)
        x = numpy_ctx.asarray(rng.standard_normal(n))
        np.testing.assert_allclose(to_numpy(fused.apply(x)), to_numpy(lazy.apply(x)), rtol=1e-10, atol=1e-12)
        # The fused matrix is the matrix product.
        np.testing.assert_allclose(to_numpy(fused.to_matrix()), A_mat @ B_mat, rtol=1e-10, atol=1e-12)

    def test_dense_chain_fuses_to_single_dense(self, numpy_ctx):
        """A @ B @ C of dense operators collapses to one DenseLinOp."""
        rng = np.random.default_rng(7)
        n = 12
        X = sc.DenseCoordinateSpace((n,), numpy_ctx)
        mats = [rng.standard_normal((n, n)) for _ in range(3)]
        A, B, C = (_dense(numpy_ctx, X, X, m) for m in mats)
        lazy = A @ B @ C
        fused = lazy.fuse()

        assert isinstance(fused, sc.DenseLinOp)
        x = numpy_ctx.asarray(rng.standard_normal(n))
        np.testing.assert_allclose(to_numpy(fused.apply(x)), to_numpy(lazy.apply(x)), rtol=1e-10, atol=1e-12)

    def test_rectangular_composition_preserves_domain_codomain(self, numpy_ctx):
        """B: X->Y, A: Y->Z fuses to a single DenseLinOp X->Z with the right shapes."""
        rng = np.random.default_rng(3)
        X = sc.DenseCoordinateSpace((5,), numpy_ctx)
        Y = sc.DenseCoordinateSpace((4,), numpy_ctx)
        Z = sc.DenseCoordinateSpace((3,), numpy_ctx)
        B = _dense(numpy_ctx, X, Y, rng.standard_normal((4, 5)))
        A = _dense(numpy_ctx, Y, Z, rng.standard_normal((3, 4)))
        lazy = A @ B
        fused = lazy.fuse()

        assert isinstance(fused, sc.DenseLinOp)
        assert fused.domain == X and fused.codomain == Z
        x = numpy_ctx.asarray(rng.standard_normal(5))
        np.testing.assert_allclose(to_numpy(fused.apply(x)), to_numpy(lazy.apply(x)), rtol=1e-10, atol=1e-12)

    def test_leaf_fuse_returns_self(self, numpy_ctx):
        """A dense leaf is already fused; fuse() returns it unchanged."""
        X = sc.DenseCoordinateSpace((4,), numpy_ctx)
        A = _dense(numpy_ctx, X, X, np.eye(4))
        assert A.fuse() is A


class TestFuseMatrixFreeRail:
    def test_matrix_free_operand_is_not_densified(self, numpy_ctx):
        """A @ M with M matrix-free stays lazy; the matrix-free leaf is preserved."""
        rng = np.random.default_rng(11)
        n = 6
        X = sc.DenseCoordinateSpace((n,), numpy_ctx)
        A_mat = rng.standard_normal((n, n))
        M_mat = rng.standard_normal((n, n))
        A = _dense(numpy_ctx, X, X, A_mat)
        M = sc.MatrixFreeLinOp(
            lambda x: numpy_ctx.asarray(M_mat) @ x,
            lambda y: numpy_ctx.asarray(M_mat).T @ y,
            X, X, numpy_ctx,
        )
        lazy = A @ M
        fused = lazy.fuse()

        # The matrix-free operand must NOT be materialized into a dense operator.
        assert not isinstance(fused, sc.DenseLinOp)
        x = numpy_ctx.asarray(rng.standard_normal(n))
        np.testing.assert_allclose(to_numpy(fused.apply(x)), to_numpy(lazy.apply(x)), rtol=1e-10, atol=1e-12)

    def test_dense_pair_around_matrix_free_fuses_only_the_dense_neighbours(self, numpy_ctx):
        """A @ B with both dense fuses even when an unrelated matrix-free op exists."""
        rng = np.random.default_rng(5)
        n = 5
        X = sc.DenseCoordinateSpace((n,), numpy_ctx)
        A = _dense(numpy_ctx, X, X, rng.standard_normal((n, n)))
        B = _dense(numpy_ctx, X, X, rng.standard_normal((n, n)))
        M = sc.MatrixFreeLinOp(lambda x: x, lambda y: y, X, X, numpy_ctx)
        lazy = (A @ B) @ M
        fused = lazy.fuse()
        # Outer composition keeps M lazy, but A @ B inside is collapsed.
        assert not isinstance(fused, sc.DenseLinOp)
        x = numpy_ctx.asarray(rng.standard_normal(n))
        np.testing.assert_allclose(to_numpy(fused.apply(x)), to_numpy(lazy.apply(x)), rtol=1e-10, atol=1e-12)


class TestFuseScaled:
    def test_real_scalar_folds_into_dense(self, numpy_ctx):
        """c · A of a dense A folds the scalar into the matrix."""
        rng = np.random.default_rng(31)
        n = 6
        X = sc.DenseCoordinateSpace((n,), numpy_ctx)
        A = _dense(numpy_ctx, X, X, rng.standard_normal((n, n)))
        lazy = 3.0 * A
        fused = lazy.fuse()
        assert isinstance(fused, sc.DenseLinOp)
        x = numpy_ctx.asarray(rng.standard_normal(n))
        y = numpy_ctx.asarray(rng.standard_normal(n))
        np.testing.assert_allclose(to_numpy(fused.apply(x)), to_numpy(lazy.apply(x)), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(to_numpy(fused.rapply(y)), to_numpy(lazy.rapply(y)), rtol=1e-10, atol=1e-12)

    def test_complex_scalar_adjoint_uses_conjugate(self, numpy_ctx):
        """A complex scalar folds with a conjugated coefficient in the adjoint."""
        rng = np.random.default_rng(33)
        n = 5
        ctx = sc.Context(sc.NumpyOps(), dtype=np.complex128)
        X = sc.DenseCoordinateSpace((n,), ctx)
        mat = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        A = _dense(ctx, X, X, mat)
        lazy = (2.0 + 1.0j) * A
        fused = lazy.fuse()
        assert isinstance(fused, sc.DenseLinOp)
        x = ctx.asarray(rng.standard_normal(n) + 1j * rng.standard_normal(n))
        y = ctx.asarray(rng.standard_normal(n) + 1j * rng.standard_normal(n))
        np.testing.assert_allclose(to_numpy(fused.apply(x)), to_numpy(lazy.apply(x)), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(to_numpy(fused.rapply(y)), to_numpy(lazy.rapply(y)), rtol=1e-10, atol=1e-12)

    def test_scaled_matrix_free_is_not_densified(self, numpy_ctx):
        rng = np.random.default_rng(35)
        n = 5
        X = sc.DenseCoordinateSpace((n,), numpy_ctx)
        M = sc.MatrixFreeLinOp(lambda x: 2.0 * x, lambda y: 2.0 * y, X, X, numpy_ctx)
        fused = (4.0 * M).fuse()
        assert not isinstance(fused, sc.DenseLinOp)
        x = numpy_ctx.asarray(rng.standard_normal(n))
        np.testing.assert_allclose(to_numpy(fused.apply(x)), 8.0 * to_numpy(x), rtol=1e-10, atol=1e-12)


class TestFuseSum:
    def test_sum_of_dense_combines_to_single_dense(self, numpy_ctx):
        rng = np.random.default_rng(41)
        n = 7
        X = sc.DenseCoordinateSpace((n,), numpy_ctx)
        A, B, C = (_dense(numpy_ctx, X, X, rng.standard_normal((n, n))) for _ in range(3))
        lazy = A + B + C
        fused = lazy.fuse()
        assert isinstance(fused, sc.DenseLinOp)
        x = numpy_ctx.asarray(rng.standard_normal(n))
        y = numpy_ctx.asarray(rng.standard_normal(n))
        np.testing.assert_allclose(to_numpy(fused.apply(x)), to_numpy(lazy.apply(x)), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(to_numpy(fused.rapply(y)), to_numpy(lazy.rapply(y)), rtol=1e-10, atol=1e-12)

    def test_sum_combines_dense_and_keeps_matrix_free_lazy(self, numpy_ctx):
        rng = np.random.default_rng(43)
        n = 6
        X = sc.DenseCoordinateSpace((n,), numpy_ctx)
        A = _dense(numpy_ctx, X, X, rng.standard_normal((n, n)))
        B = _dense(numpy_ctx, X, X, rng.standard_normal((n, n)))
        M = sc.MatrixFreeLinOp(lambda x: x, lambda y: y, X, X, numpy_ctx)
        lazy = A + M + B
        fused = lazy.fuse()
        # Two dense terms combine; the matrix-free term stays lazy.
        assert not isinstance(fused, sc.DenseLinOp)
        x = numpy_ctx.asarray(rng.standard_normal(n))
        np.testing.assert_allclose(to_numpy(fused.apply(x)), to_numpy(lazy.apply(x)), rtol=1e-10, atol=1e-12)


class TestFuseAdjoint:
    def test_adjoint_of_dense_composition_fuses_inner(self, numpy_ctx):
        rng = np.random.default_rng(51)
        n = 5
        X = sc.DenseCoordinateSpace((n,), numpy_ctx)
        A = _dense(numpy_ctx, X, X, rng.standard_normal((n, n)))
        B = _dense(numpy_ctx, X, X, rng.standard_normal((n, n)))
        lazy = (A @ B).H
        fused = lazy.fuse()
        x = numpy_ctx.asarray(rng.standard_normal(n))
        y = numpy_ctx.asarray(rng.standard_normal(n))
        np.testing.assert_allclose(to_numpy(fused.apply(y)), to_numpy(lazy.apply(y)), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(to_numpy(fused.rapply(x)), to_numpy(lazy.rapply(x)), rtol=1e-10, atol=1e-12)


class TestFuseTreeOperators:
    def _components(self, space, value):
        return space._components(value)

    def test_block_diagonal_fuses_each_block(self, numpy_ctx):
        """A composed-dense block collapses to one DenseLinOp; the operator stays correct."""
        rng = np.random.default_rng(61)
        n = 5
        X = sc.DenseCoordinateSpace((n,), numpy_ctx)
        A = _dense(numpy_ctx, X, X, rng.standard_normal((n, n)))
        B = _dense(numpy_ctx, X, X, rng.standard_normal((n, n)))
        C = _dense(numpy_ctx, X, X, rng.standard_normal((n, n)))
        bd = sc.BlockDiagonalLinOp.from_operators((A @ B, C))
        fused = bd.fuse()

        # The composed-dense block is now a single DenseLinOp (newly foldable by
        # the block-diagonal dispatch spec).
        assert isinstance(fused.parts[0], sc.DenseLinOp)
        assert isinstance(fused.parts[1], sc.DenseLinOp)
        x = bd.domain._from_components(
            (numpy_ctx.asarray(rng.standard_normal(n)), numpy_ctx.asarray(rng.standard_normal(n)))
        )
        f = self._components(fused.codomain, fused.apply(x))
        g = self._components(bd.codomain, bd.apply(x))
        for fi, gi in zip(f, g):
            np.testing.assert_allclose(to_numpy(fi), to_numpy(gi), rtol=1e-10, atol=1e-12)

    def test_stacked_fuses_each_component(self, numpy_ctx):
        rng = np.random.default_rng(63)
        n = 4
        X = sc.DenseCoordinateSpace((n,), numpy_ctx)
        comps = [_dense(numpy_ctx, X, X, rng.standard_normal((n, n))) @ _dense(numpy_ctx, X, X, rng.standard_normal((n, n))) for _ in range(3)]
        S = sc.BlockMatrixLinOp.stack(tuple(comps))
        fused = S.fuse()
        assert all(isinstance(p, sc.DenseLinOp) for p in fused.parts)
        x = numpy_ctx.asarray(rng.standard_normal(n))
        f = self._components(fused.codomain, fused.apply(x))
        g = self._components(S.codomain, S.apply(x))
        for fi, gi in zip(f, g):
            np.testing.assert_allclose(to_numpy(fi), to_numpy(gi), rtol=1e-10, atol=1e-12)

    def test_sum_to_single_fuses_each_component(self, numpy_ctx):
        rng = np.random.default_rng(65)
        n = 4
        X = sc.DenseCoordinateSpace((n,), numpy_ctx)
        comps = [_dense(numpy_ctx, X, X, rng.standard_normal((n, n))) @ _dense(numpy_ctx, X, X, rng.standard_normal((n, n))) for _ in range(3)]
        T = sc.BlockMatrixLinOp.from_operators(tuple(comps))
        fused = T.fuse()
        assert all(isinstance(p, sc.DenseLinOp) for p in fused.parts)
        x = T.domain._from_components(tuple(numpy_ctx.asarray(rng.standard_normal(n)) for _ in range(3)))
        np.testing.assert_allclose(to_numpy(fused.apply(x)), to_numpy(T.apply(x)), rtol=1e-10, atol=1e-12)


class TestFuseMaterializeOptIn:
    def test_default_leaves_matrix_free_intact(self, numpy_ctx):
        """fuse() (materialize=False) never densifies a matrix-free leaf."""
        n = 4
        X = sc.DenseCoordinateSpace((n,), numpy_ctx)
        M = sc.MatrixFreeLinOp(lambda x: x, lambda y: y, X, X, numpy_ctx)
        assert M.fuse() is M
        assert not isinstance(M.fuse(), sc.DenseLinOp)

    def test_materialize_true_densifies_matrix_free(self, numpy_ctx):
        """fuse(materialize=True) probes a matrix-free op into a DenseLinOp."""
        rng = np.random.default_rng(71)
        n = 5
        X = sc.DenseCoordinateSpace((n,), numpy_ctx)
        M_mat = rng.standard_normal((n, n))
        M = sc.MatrixFreeLinOp(
            lambda x: numpy_ctx.asarray(M_mat) @ x,
            lambda y: numpy_ctx.asarray(M_mat).T @ y,
            X, X, numpy_ctx,
        )
        fused = M.fuse(materialize=True)
        assert isinstance(fused, sc.DenseLinOp)
        np.testing.assert_allclose(to_numpy(fused.to_matrix()), M_mat, rtol=1e-10, atol=1e-12)

    def test_materialize_true_collapses_whole_expression(self, numpy_ctx):
        """With materialize=True a dense @ matrix-free chain collapses to one dense."""
        rng = np.random.default_rng(73)
        n = 5
        X = sc.DenseCoordinateSpace((n,), numpy_ctx)
        A_mat = rng.standard_normal((n, n))
        M_mat = rng.standard_normal((n, n))
        A = _dense(numpy_ctx, X, X, A_mat)
        M = sc.MatrixFreeLinOp(
            lambda x: numpy_ctx.asarray(M_mat) @ x,
            lambda y: numpy_ctx.asarray(M_mat).T @ y,
            X, X, numpy_ctx,
        )
        lazy = A @ M
        # Safe default keeps it lazy; explicit opt-in collapses to one dense op.
        assert not isinstance(lazy.fuse(), sc.DenseLinOp)
        fused = lazy.fuse(materialize=True)
        assert isinstance(fused, sc.DenseLinOp)
        x = numpy_ctx.asarray(rng.standard_normal(n))
        np.testing.assert_allclose(to_numpy(fused.apply(x)), to_numpy(lazy.apply(x)), rtol=1e-10, atol=1e-12)


class TestFuseMetricAdjoint:
    def test_weighted_composition_adjoint_is_consistent(self, numpy_ctx):
        """On a non-Euclidean (weighted) space, the fused metric adjoint matches.

        The shared middle-space Riesz maps cancel, so the fused DenseLinOp's
        metric adjoint equals B* @ A* up to rounding — the load-bearing
        correctness claim for fusing across a non-Euclidean geometry.
        """
        rng = np.random.default_rng(21)
        n = 4
        weights = numpy_ctx.asarray(np.array([2.0, 5.0, 11.0, 3.0]))
        W = sc.DenseCoordinateSpace((n,), numpy_ctx, geometry=sc.WeightedInnerProduct(weights))
        A = _dense(numpy_ctx, W, W, rng.standard_normal((n, n)))
        B = _dense(numpy_ctx, W, W, rng.standard_normal((n, n)))
        lazy = A @ B
        fused = lazy.fuse()
        assert isinstance(fused, sc.DenseLinOp)

        x = numpy_ctx.asarray(rng.standard_normal(n))
        y = numpy_ctx.asarray(rng.standard_normal(n))
        np.testing.assert_allclose(to_numpy(fused.apply(x)), to_numpy(lazy.apply(x)), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(to_numpy(fused.rapply(y)), to_numpy(lazy.rapply(y)), rtol=1e-10, atol=1e-12)


@pytest.mark.regression("fusion-projection")
@pytest.mark.covers("ComposedLinOp.fuse")
def test_fusion_preserves_intermediate_hermitian_projection(numpy_complex_ctx):
    ctx = numpy_complex_ctx
    X = sc.DenseCoordinateSpace((2, 2), ctx)
    H = sc.HermitianSpace(2, ctx=ctx)
    identity = ctx.asarray(np.eye(4).reshape((2, 2, 2, 2)))
    project = sc.DenseLinOp(identity, X, H)
    include = sc.DenseLinOp(identity, H, X)
    x = ctx.asarray([[0, 1j], [2, 1]])
    expected = (x + x.conj().T) / 2
    fused = (include @ project).fuse()
    for evaluate in (fused.apply, fused.rapply):
        np.testing.assert_allclose(evaluate(x), expected)
    for evaluate in (fused.vapply, fused.rvapply):
        np.testing.assert_allclose(evaluate(x[None]), expected[None])


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.regression("hermitian-materialization")
@pytest.mark.covers("MatrixFreeLinOp.to_matrix", "MatrixFreeLinOp.fuse")
def test_materialize_imaginary_hermitian_directions(backend):
    from tests.linalg._helpers import ops_for_backend

    if backend != "numpy":
        pytest.importorskip(backend)
    ctx = sc.Context(ops_for_backend(backend), np.complex64)
    H = sc.HermitianSpace(2, ctx=ctx)
    X = sc.DenseCoordinateSpace((2, 2), ctx)
    h = ctx.asarray([[1, 1j], [-1j, -2]])
    x = ctx.asarray([[1j, 2j], [1, -3]])
    expected = (to_numpy(x) + to_numpy(x).conj().T) / 2
    conj = sc.MatrixFreeLinOp(lambda h: h.conj(), lambda h: h.conj(), H, H)
    proj = sc.MatrixFreeLinOp(H.symmetrize, lambda h: h, X, H)
    np.testing.assert_allclose(to_numpy(conj.to_matrix()) @ to_numpy(h).ravel(),
                               to_numpy(h).conj().ravel())
    np.testing.assert_allclose(to_numpy(proj.fuse(materialize=True).apply(x)), expected)


@pytest.mark.regression("conjugation-materialization")
def test_real_linear_map_without_complex_matrix(numpy_complex_ctx):
    X = sc.DenseCoordinateSpace((2,), numpy_complex_ctx)
    conj = sc.MatrixFreeLinOp(np.conj, np.conj, X, X)
    with pytest.raises(sc.CapabilityError, match="complex coordinate matrix"):
        conj.fuse(materialize=True)
