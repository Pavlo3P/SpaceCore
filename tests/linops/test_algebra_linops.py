"""Tests for the algebra LinOps in :mod:`spacecore.linop._algebra`.

Checklist items 4–10, one class per LinOp:

* :class:`spacecore.IdentityLinOp` — apply / rapply identity, ``H is self``-ish,
  ``to_dense = I``, ``is_hermitian = True``.
* :class:`spacecore.ZeroLinOp` — apply returns codomain zero, ``H`` is
  ``ZeroLinOp(cod, dom)``, ``is_hermitian = True`` iff square.
* :class:`spacecore.ScaledLinOp` — apply = α·op.apply, rapply = conj(α)·op.rapply,
  batched, ``_convert``.
* :class:`spacecore.SumLinOp` — apply sums parts, ``parts`` property, batched.
* :class:`spacecore.ComposedLinOp` — apply = left∘right, rapply = right.H∘left.H.
* :class:`spacecore.MatrixFreeLinOp` — supplied callables used verbatim,
  ``rapply`` NOT wrapped by Riesz on non-Euclidean (ADR-009), pytree round-trip
  preserves callables.
* ``_AdjointViewLinOp`` (the ``op.H`` return) — apply == op.rapply,
  rapply == op.apply, ``.H is op`` (idempotent double-adjoint).
"""
from __future__ import annotations

import numpy as np
import pytest

import spacecore as sc

from tests.linalg._helpers import backend_params, make_ctx
from tests._helpers import (
    has_jax,
    has_torch,
    jax_complex_dtype,
    to_numpy,
    torch_complex_dtype,
)


# ===========================================================================
# IdentityLinOp
# ===========================================================================
class TestIdentityLinOp:
    def test_apply_returns_input(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        op = sc.IdentityLinOp(X, numpy_ctx)
        x = X.element(numpy_ctx.asarray([1.0, 2.0, 3.0]))
        np.testing.assert_allclose(op.apply(x).value, x.value)

    def test_apply_unchecked_reuses_input_payload(self, numpy_ctx):
        """With checks disabled both actions reuse the original array."""
        X = sc.DenseCoordinateSpace((3,), numpy_ctx, check_level="none")
        op = sc.IdentityLinOp(X, numpy_ctx, check_level="none")
        x = X.element(numpy_ctx.asarray([1.0, 2.0, 3.0]))
        assert op.check_level == "none"
        for action in (op.apply, op.rapply):
            result = action(x)
            assert result.space == X
            assert result.value is x.value

    def test_rapply_returns_input(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        op = sc.IdentityLinOp(X, numpy_ctx)
        x = X.element(numpy_ctx.asarray([1.0, 2.0, 3.0]))
        np.testing.assert_allclose(op.rapply(x).value, x.value)

    def test_to_dense_is_identity_matrix(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        op = sc.IdentityLinOp(X, numpy_ctx)
        np.testing.assert_allclose(to_numpy(op.to_dense()), np.eye(3))

    @pytest.mark.covers("IdentityLinOp.is_hermitian")
    def test_is_hermitian_true(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        assert sc.IdentityLinOp(X, numpy_ctx).is_hermitian() is True

    def test_equality(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        Y = sc.DenseCoordinateSpace((4,), numpy_ctx)
        assert sc.IdentityLinOp(X, numpy_ctx) == sc.IdentityLinOp(X, numpy_ctx)
        assert sc.IdentityLinOp(X, numpy_ctx) != sc.IdentityLinOp(Y, numpy_ctx)

    def test_pytree_round_trip(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        op = sc.IdentityLinOp(X, numpy_ctx)
        children, aux = op.tree_flatten()
        rebuilt = sc.IdentityLinOp.tree_unflatten(aux, children)
        assert rebuilt == op


# ===========================================================================
# ZeroLinOp
# ===========================================================================
class TestZeroLinOp:
    def test_apply_returns_codomain_zero(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((2,), numpy_ctx)
        Y = sc.DenseCoordinateSpace((3,), numpy_ctx)
        op = sc.ZeroLinOp(X, Y, numpy_ctx)
        out = op.apply(X.element(numpy_ctx.asarray([1.0, 2.0])))
        np.testing.assert_allclose(out.value, np.zeros(3))

    def test_rapply_returns_domain_zero(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((2,), numpy_ctx)
        Y = sc.DenseCoordinateSpace((3,), numpy_ctx)
        op = sc.ZeroLinOp(X, Y, numpy_ctx)
        out = op.rapply(Y.element(numpy_ctx.asarray([1.0, 2.0, 3.0])))
        np.testing.assert_allclose(out.value, np.zeros(2))

    def test_H_is_zero_with_swapped_spaces(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((2,), numpy_ctx)
        Y = sc.DenseCoordinateSpace((3,), numpy_ctx)
        op = sc.ZeroLinOp(X, Y, numpy_ctx)
        # H.apply(y) returns op.rapply(y), which is domain.zeros() of shape (2,).
        out = op.H.apply(Y.element(numpy_ctx.asarray([1.0, 2.0, 3.0])))
        np.testing.assert_allclose(out.value, np.zeros(2))

    def test_is_hermitian_true_when_square(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((2,), numpy_ctx)
        assert sc.ZeroLinOp(X, X, numpy_ctx).is_hermitian() is True

    @pytest.mark.covers("ZeroLinOp.is_hermitian")
    def test_is_hermitian_false_when_rectangular(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((2,), numpy_ctx)
        Y = sc.DenseCoordinateSpace((3,), numpy_ctx)
        assert sc.ZeroLinOp(X, Y, numpy_ctx).is_hermitian() is False

    def test_to_dense_is_zero_matrix(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((2,), numpy_ctx)
        Y = sc.DenseCoordinateSpace((3,), numpy_ctx)
        op = sc.ZeroLinOp(X, Y, numpy_ctx)
        np.testing.assert_allclose(to_numpy(op.to_dense()), np.zeros((3, 2)))

    def test_pytree_round_trip(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((2,), numpy_ctx)
        Y = sc.DenseCoordinateSpace((3,), numpy_ctx)
        op = sc.ZeroLinOp(X, Y, numpy_ctx)
        children, aux = op.tree_flatten()
        rebuilt = sc.ZeroLinOp.tree_unflatten(aux, children)
        assert rebuilt == op


# ===========================================================================
# ScaledLinOp
# ===========================================================================
class TestScaledLinOp:
    def test_apply_scales_underlying_apply(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        identity = sc.IdentityLinOp(X, numpy_ctx)
        op = sc.ScaledLinOp(3.0, identity)
        np.testing.assert_allclose(op.apply(X.element(numpy_ctx.asarray([1.0, 2.0, 3.0]))).value,
                                   [3.0, 6.0, 9.0])

    def test_rapply_conjugates_scalar_on_complex(self, numpy_complex_ctx):
        """rapply = conj(alpha) * op.rapply(y) on complex."""
        X = sc.DenseCoordinateSpace((2,), numpy_complex_ctx)
        identity = sc.IdentityLinOp(X, numpy_complex_ctx)
        alpha = 2.0 + 3.0j
        op = sc.ScaledLinOp(alpha, identity)
        y = X.element(numpy_complex_ctx.asarray([1.0 + 0.0j, 0.0 + 1.0j]))
        np.testing.assert_allclose(op.rapply(y).value,
                                   np.conj(alpha) * to_numpy(y.value))

    def test_rapply_real_scalar_is_unchanged(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        identity = sc.IdentityLinOp(X, numpy_ctx)
        op = sc.ScaledLinOp(2.5, identity)
        y = X.element(numpy_ctx.asarray([1.0, 2.0, 3.0]))
        np.testing.assert_allclose(op.rapply(y).value, [2.5, 5.0, 7.5])

    def test_scalar_property(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        op = sc.ScaledLinOp(7.0, sc.IdentityLinOp(X, numpy_ctx))
        assert op.scalar == 7.0


# ===========================================================================
# SumLinOp
# ===========================================================================
class TestSumLinOp:
    def test_apply_sums_part_actions(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        a = sc.IdentityLinOp(X, numpy_ctx)
        b = sc.IdentityLinOp(X, numpy_ctx)
        op = sc.SumLinOp((a, b))
        x = X.element(numpy_ctx.asarray([1.0, 2.0, 3.0]))
        np.testing.assert_allclose(op.apply(x).value, 2.0 * to_numpy(x.value))

    def test_rapply_sums_part_adjoints(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        a = sc.IdentityLinOp(X, numpy_ctx)
        b = sc.IdentityLinOp(X, numpy_ctx)
        op = sc.SumLinOp((a, b))
        y = X.element(numpy_ctx.asarray([1.0, 2.0, 3.0]))
        np.testing.assert_allclose(op.rapply(y).value, 2.0 * to_numpy(y.value))

    def test_parts_property(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        a = sc.IdentityLinOp(X, numpy_ctx)
        b = sc.IdentityLinOp(X, numpy_ctx)
        op = sc.SumLinOp((a, b))
        assert len(op.parts) == 2


# ===========================================================================
# ComposedLinOp
# ===========================================================================
class TestComposedLinOp:
    def test_apply_is_left_of_right(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((2,), numpy_ctx)
        A = sc.DenseLinOp(numpy_ctx.asarray([[2.0, 0.0], [0.0, 3.0]]), X, X, numpy_ctx)
        B = sc.DenseLinOp(numpy_ctx.asarray([[5.0, 0.0], [0.0, 7.0]]), X, X, numpy_ctx)
        op = sc.ComposedLinOp(A, B)  # A @ B
        x = X.element(numpy_ctx.asarray([1.0, 1.0]))
        np.testing.assert_allclose(op.apply(x).value, [10.0, 21.0])

    def test_rapply_is_right_H_of_left_H(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((2,), numpy_ctx)
        A = sc.DenseLinOp(numpy_ctx.asarray([[2.0, 0.0], [0.0, 3.0]]), X, X, numpy_ctx)
        B = sc.DenseLinOp(numpy_ctx.asarray([[5.0, 0.0], [0.0, 7.0]]), X, X, numpy_ctx)
        op = sc.ComposedLinOp(A, B)
        # (A @ B).rapply(y) = B.rapply(A.rapply(y)) = B^T A^T y
        y = X.element(numpy_ctx.asarray([1.0, 1.0]))
        np.testing.assert_allclose(op.rapply(y).value, [10.0, 21.0])


# ===========================================================================
# is_hermitian structural inference (ComposedLinOp / ScaledLinOp / SumLinOp)
# ===========================================================================
class TestAlgebraIsHermitian:
    @pytest.fixture
    def dense_A(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        M = numpy_ctx.asarray([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])
        return sc.DenseLinOp(M, X, X, numpy_ctx), X

    @pytest.mark.covers("ComposedLinOp.is_hermitian")
    def test_gram_product_left_adjoint_is_true(self, dense_A):
        """A.H @ A is a Gram product, self-adjoint in any geometry."""
        A, _ = dense_A
        assert (A.H @ A).is_hermitian() is True

    def test_gram_product_right_adjoint_is_true(self, dense_A):
        """A @ A.H is also a Gram product (L @ L.H)."""
        A, _ = dense_A
        assert (A @ A.H).is_hermitian() is True

    def test_real_scaled_identity_is_true(self, dense_A):
        _, X = dense_A
        ctx = X.ctx
        assert (2.5 * sc.IdentityLinOp(X, ctx)).is_hermitian() is True

    def test_normal_operator_sum_is_true(self, dense_A):
        """A.H @ A + lam * Identity with real lam is provably Hermitian."""
        A, X = dense_A
        ctx = X.ctx
        B = A.H @ A + 0.5 * sc.IdentityLinOp(X, ctx)
        assert B.is_hermitian() is True

    def test_non_gram_composition_is_none(self, dense_A):
        """A @ B with B != A.H is not cheaply decidable; never True/False."""
        A, X = dense_A
        ctx = X.ctx
        B = sc.DenseLinOp(
            ctx.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]), X, X, ctx
        )
        assert (A @ B).is_hermitian() is None

    @pytest.mark.covers("ScaledLinOp.is_hermitian")
    def test_complex_scaled_hermitian_is_none(self, numpy_complex_ctx):
        """A non-real scalar breaks Hermiticity propagation, so the verdict is None."""
        X = sc.DenseCoordinateSpace((3,), numpy_complex_ctx)
        op = sc.ScaledLinOp(1j, sc.IdentityLinOp(X, numpy_complex_ctx))
        assert op.is_hermitian() is None

    @pytest.mark.covers("SumLinOp.is_hermitian", "MatrixFreeLinOp.is_hermitian", "LinOp.is_hermitian")
    def test_sum_with_unknown_part_is_none(self, dense_A):
        """A SumLinOp containing a matrix-free (None) part is None."""
        A, X = dense_A
        ctx = X.ctx
        M = ctx.asarray([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])
        mf = sc.MatrixFreeLinOp(lambda x: M @ x, lambda y: M.T @ y, X, X, ctx)
        assert mf.is_hermitian() is None
        assert sc.SumLinOp((A.H @ A, mf)).is_hermitian() is None


class TestWeightedSpaceIsHermitian:
    @pytest.fixture
    def weighted(self, numpy_ctx):
        W = sc.DenseCoordinateSpace(
            (3,), numpy_ctx, geometry=sc.WeightedInnerProduct(numpy_ctx.asarray([2.0, 5.0, 11.0]))
        )
        M = numpy_ctx.asarray([[6.0, 1.0, 0.5], [1.0, 5.0, -0.25], [0.5, -0.25, 4.0]])
        return sc.DenseLinOp(M, W, W, numpy_ctx), W

    def test_symmetric_matrix_on_weighted_space_is_false(self, weighted):
        """A symmetric matrix is NOT self-adjoint under a weighted inner product."""
        A, _ = weighted
        assert A.is_hermitian() is False

    def test_normal_operator_on_weighted_space_is_true(self, weighted):
        """A.H @ A + lam * Identity is self-adjoint even in weighted geometry."""
        A, W = weighted
        ctx = W.ctx
        B = A.H @ A + 0.5 * sc.IdentityLinOp(W, ctx)
        assert B.is_hermitian() is True


# ===========================================================================
# MatrixFreeLinOp — supplied callables used verbatim
# ===========================================================================
class TestMatrixFreeLinOp:
    def test_apply_uses_supplied_forward(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        called = []

        def fwd(x):
            called.append("fwd")
            return x * 2.0

        op = sc.MatrixFreeLinOp(fwd, lambda y: y, X, X, numpy_ctx)
        out = op.apply(X.element(numpy_ctx.asarray([1.0, 2.0, 3.0])))
        assert called == ["fwd"]
        np.testing.assert_allclose(out.value, [2.0, 4.0, 6.0])

    @pytest.mark.parametrize(("backend", "dtype"), backend_params(cupy=False))
    def test_matrix_free_actions_receive_stored_factors(self, backend, dtype):
        ctx = make_ctx(backend, dtype, check_level="standard" if backend == "numpy" else "none")
        H = sc.HermitianSpace(3, ctx=ctx)
        x = H.element((ctx.asarray([[1.0], [2.0], [3.0]]), ctx.asarray([-2.0])))

        def double(factors):
            return sc.Factors(factors.U, 2 * factors.d)

        op = sc.MatrixFreeLinOp(double, double, H, H)

        def both(v):
            return op.apply(v), op.rapply(v)

        if backend == "jax":
            both = pytest.importorskip("jax").jit(both)
        elif backend == "torch":
            both = pytest.importorskip("torch").compile(both, fullgraph=True)
        for result in both(x):
            assert result.space == H
            assert isinstance(result.value, sc.Factors)
            np.testing.assert_array_equal(to_numpy(result.value.U), to_numpy(x.value.U))
            np.testing.assert_array_equal(to_numpy(result.value.d), [-4.0])

    def test_rapply_uses_supplied_reverse_verbatim(self, numpy_ctx):
        """ADR-009: ``rapply`` calls the user callable directly, no Riesz wrapping."""
        weights = numpy_ctx.asarray([2.0, 3.0])
        X = sc.DenseCoordinateSpace(
            (2,), numpy_ctx, geometry=sc.WeightedInnerProduct(weights),
        )
        called = []

        def rev(y):
            called.append(y)
            return y * 5.0  # user's chosen adjoint, untouched by Riesz

        # Deliberately verbatim: this test pins that the supplied reverse is
        # stored as-is. Declaring the flag states the intent and skips the advisory.
        op = sc.MatrixFreeLinOp(
            lambda x: x, rev, X, X, numpy_ctx, euclidean_adjoint=False
        )
        out = op.rapply(X.element(numpy_ctx.asarray([1.0, 2.0])))
        assert len(called) == 1
        np.testing.assert_allclose(out.value, [5.0, 10.0])

    def test_pytree_round_trip_preserves_callables(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)

        def fwd(x):
            return x * 2.0

        def rev(y):
            return y * 3.0

        op = sc.MatrixFreeLinOp(fwd, rev, X, X, numpy_ctx)
        children, aux = op.tree_flatten()
        rebuilt = sc.MatrixFreeLinOp.tree_unflatten(aux, children)
        x = X.element(numpy_ctx.asarray([1.0, 2.0, 3.0]))
        np.testing.assert_allclose(rebuilt.apply(x).value, op.apply(x).value)
        np.testing.assert_allclose(rebuilt.rapply(x).value, op.rapply(x).value)


# ===========================================================================
# _AdjointViewLinOp — A.H
# ===========================================================================
class TestAdjointViewLinOp:
    def test_view_apply_equals_op_rapply(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((2,), numpy_ctx)
        Y = sc.DenseCoordinateSpace((3,), numpy_ctx)
        A = sc.DenseLinOp(
            numpy_ctx.asarray([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), X, Y, numpy_ctx,
        )
        view = A.H
        y = Y.element(numpy_ctx.asarray([1.0, -1.0, 2.0]))
        np.testing.assert_allclose(view.apply(y).value, A.rapply(y).value)

    def test_view_rapply_equals_op_apply(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((2,), numpy_ctx)
        Y = sc.DenseCoordinateSpace((3,), numpy_ctx)
        A = sc.DenseLinOp(
            numpy_ctx.asarray([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), X, Y, numpy_ctx,
        )
        view = A.H
        x = X.element(numpy_ctx.asarray([1.0, 2.0]))
        np.testing.assert_allclose(view.rapply(x).value, A.apply(x).value)

    def test_view_H_returns_original(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((2,), numpy_ctx)
        op = sc.IdentityLinOp(X, numpy_ctx)
        # The double-adjoint view returns the original operator.
        assert op.H.H is op

    def test_view_swaps_domain_and_codomain(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((2,), numpy_ctx)
        Y = sc.DenseCoordinateSpace((3,), numpy_ctx)
        A = sc.DenseLinOp(
            numpy_ctx.asarray([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), X, Y, numpy_ctx,
        )
        assert A.H.domain == A.codomain
        assert A.H.codomain == A.domain


# ===========================================================================
# Shared helpers for folded coverage
# ===========================================================================
def _assert_adjoint_identity(op, x, y, rtol=1e-6, atol=1e-6):
    """Check ``<A x, y>_cod == <x, A* y>_dom`` using the space inner products."""
    lhs = op.codomain.inner(op.apply(x), y)
    rhs = op.domain.inner(x, op.rapply(y))
    np.testing.assert_allclose(to_numpy(lhs), to_numpy(rhs), rtol=rtol, atol=atol)


def _weighted_space_class():
    """A ``DenseCoordinateSpace`` subclass carrying explicit weights (for ADR-009)."""

    class WeightedVectorSpace(sc.DenseCoordinateSpace):
        def __init__(self, weights, ctx):
            self.weights = ctx.asarray(weights)
            super().__init__(
                tuple(self.weights.shape), ctx,
                geometry=sc.WeightedInnerProduct(self.weights),
            )

        def _convert(self, new_ctx):
            return WeightedVectorSpace(new_ctx.asarray(self.weights), new_ctx)

        def __eq__(self, other):
            return (
                type(other) is type(self)
                and super().__eq__(other)
                and np.allclose(to_numpy(self.weights), to_numpy(other.weights))
            )

        def __hash__(self):
            return super().__hash__()

    return WeightedVectorSpace


def _non_euclidean_matrix_free_fixture(ctx):
    """Return a non-Euclidean matrix-free operator plus probe data (ADR-009)."""
    WeightedVectorSpace = _weighted_space_class()
    gx = np.array([2.0, 5.0])
    gy = np.array([3.0, 7.0, 11.0])
    matrix_np = np.array([[1.0, -2.0], [0.5, 3.0], [4.0, -1.0]])
    metric_adjoint_np = np.diag(1.0 / gx) @ matrix_np.T @ np.diag(gy)

    domain = WeightedVectorSpace(gx, ctx)
    codomain = WeightedVectorSpace(gy, ctx)
    matrix = ctx.asarray(matrix_np)
    metric_adjoint = ctx.asarray(metric_adjoint_np)

    # ``metric_adjoint`` is already the metric adjoint, hence the explicit flag.
    op = sc.MatrixFreeLinOp(
        lambda z: matrix @ z, lambda w: metric_adjoint @ w, domain, codomain, ctx,
        euclidean_adjoint=False,
    )
    return {
        "op": op,
        "domain": domain,
        "codomain": codomain,
        "matrix_np": matrix_np,
        "metric_adjoint_np": metric_adjoint_np,
        "gx": gx,
        "gy": gy,
        "x": ctx.asarray([0.25, -1.5]),
        "y": ctx.asarray([2.0, -0.5, 1.25]),
        "ys": ctx.asarray([[2.0, -0.5, 1.25], [-1.0, 3.0, 0.75]]),
    }


def _complex_matrix():
    return np.array(
        [
            [1.0 + 2.0j, 3.0 - 1.0j],
            [-2.0 + 0.5j, 0.25 + 4.0j],
            [1.5 - 3.0j, -0.75 + 2.0j],
        ]
    )


def _algebra_cases(ctx):
    """The 7 algebra-class cases ``(op, x, y)`` over a complex context.

    Order matches the legacy parametrization in test_algebra.py: Scaled, Sum,
    Composed, Zero, Identity, MatrixFree, AdjointView.
    """
    dom = sc.DenseCoordinateSpace((2,), ctx)
    cod = sc.DenseCoordinateSpace((3,), ctx)
    matrix = ctx.asarray(_complex_matrix())
    A = sc.DenseLinOp(matrix, dom, cod, ctx)
    B = sc.DenseLinOp(ctx.asarray((0.5 - 0.25j) * _complex_matrix()), dom, cod, ctx)
    C = sc.DenseLinOp(
        ctx.asarray([[2.0 - 1.0j, -0.5 + 0.25j], [1.25 + 2.0j, -3.0 + 0.5j]]), dom, dom, ctx,
    )
    x = dom.element(ctx.asarray([2.0 - 1.0j, -0.5 + 0.25j]))
    y = cod.element(ctx.asarray([1.0 + 0.5j, -2.0j, 0.75 - 1.25j]))
    z = dom.element(ctx.asarray([-1.0 + 0.5j, 2.0 - 0.25j]))
    matrix_free = sc.MatrixFreeLinOp(
        lambda v: matrix @ v,
        lambda w: ctx.ops.conj(ctx.ops.transpose(matrix)) @ w,
        dom,
        cod,
        ctx,
    )
    return [
        ((2.0 + 3.0j) * A, x, y),
        (A + B, x, y),
        (A @ C, z, y),
        (sc.ZeroLinOp(dom, cod, ctx), x, y),
        (sc.IdentityLinOp(dom, ctx), x, x),
        (matrix_free, x, y),
        (A.H, y, x),
    ]


# ===========================================================================
# MatrixFreeLinOp.from_coordinate_adjoint — ADR-009 metric wrapping
# (folded from test_adjoint_identity.py)
# ===========================================================================
class TestMatrixFreeFromCoordinateAdjoint:
    def test_rejects_non_euclidean_space_without_riesz_maps(self, numpy_ctx):
        """from_coordinate_adjoint refuses a non-Euclidean space lacking Riesz maps.

        Source: legacy test_adjoint_identity.py
        ::test_non_euclidean_space_without_riesz_maps_is_rejected (the
        from_coordinate_adjoint sub-assert; the DenseLinOp/DiagonalLinOp
        sub-asserts live in test_dense_linop.py / test_diagonal_linop.py).
        """
        class BrokenInnerProduct(sc.InnerProduct):
            def inner(self, ops, x, y):
                return ops.vdot(x, 2.0 * y)

        class BrokenSpace(sc.DenseCoordinateSpace):
            def __init__(self, shape, ctx):
                super().__init__(shape, ctx)
                self.geometry = BrokenInnerProduct()

        space = BrokenSpace((2,), numpy_ctx)
        # The Riesz-map requirement moved into ``__init__`` behind
        # ``euclidean_adjoint=True``, which this classmethod delegates to, so the
        # message now names both entry points rather than only the classmethod.
        with pytest.raises(ValueError, match="from_coordinate_adjoint"):
            sc.MatrixFreeLinOp.from_coordinate_adjoint(
                lambda x: x, lambda y: y, space, space, numpy_ctx
            )

    def test_wraps_coordinate_adjoint_to_metric_adjoint(self, numpy_ctx):
        """The supplied Euclidean coordinate adjoint is Riesz-wrapped to the metric adjoint."""
        fixture = _non_euclidean_matrix_free_fixture(numpy_ctx)
        domain = fixture["domain"]
        codomain = fixture["codomain"]
        matrix = numpy_ctx.asarray(fixture["matrix_np"])
        metric_adjoint_np = fixture["metric_adjoint_np"]
        x = fixture["domain"].element(fixture["x"])
        y = fixture["codomain"].element(fixture["y"])

        def apply(z):
            return matrix @ z

        def coordinate_rapply(w):
            return matrix.T @ w

        op = sc.MatrixFreeLinOp.from_coordinate_adjoint(
            apply, coordinate_rapply, domain, codomain, numpy_ctx,
        )
        np.testing.assert_allclose(op.apply(x).value, apply(x.value))
        np.testing.assert_allclose(op.rapply(y).value, metric_adjoint_np @ y.value)
        assert not np.allclose(op.rapply(y).value, coordinate_rapply(y.value))
        _assert_adjoint_identity(op, x, y)

    def test_distinct_from_direct_constructor(self, numpy_ctx):
        """``from_coordinate_adjoint`` wraps the callable; the direct constructor stores it verbatim."""
        fixture = _non_euclidean_matrix_free_fixture(numpy_ctx)
        domain = fixture["domain"]
        codomain = fixture["codomain"]
        matrix = numpy_ctx.asarray(fixture["matrix_np"])
        metric_adjoint = numpy_ctx.asarray(fixture["metric_adjoint_np"])
        y = fixture["codomain"].element(fixture["y"])

        def apply(z):
            return matrix @ z

        def metric_rapply(w):
            return metric_adjoint @ w

        def coordinate_rapply(w):
            return matrix.T @ w

        direct = sc.MatrixFreeLinOp(
            apply, metric_rapply, domain, codomain, numpy_ctx, euclidean_adjoint=False
        )
        wrapped = sc.MatrixFreeLinOp.from_coordinate_adjoint(
            apply, coordinate_rapply, domain, codomain, numpy_ctx,
        )
        assert direct.rapply_fn is metric_rapply
        assert wrapped.rapply_fn is not coordinate_rapply
        np.testing.assert_allclose(direct.rapply(y).value, metric_rapply(y.value))
        np.testing.assert_allclose(wrapped.rapply(y).value, metric_rapply(y.value))
        assert not np.allclose(wrapped.rapply(y).value, coordinate_rapply(y.value))

    def test_direct_constructor_rapply_not_riesz_wrapped_on_non_euclidean(self, numpy_ctx):
        """ADR-009: a directly supplied ``rapply`` is used verbatim, never Riesz-corrected."""
        fixture = _non_euclidean_matrix_free_fixture(numpy_ctx)
        op = fixture["op"]
        x = fixture["domain"].element(fixture["x"])
        y = fixture["codomain"].element(fixture["y"])
        matrix_np = fixture["matrix_np"]
        metric_adjoint_np = fixture["metric_adjoint_np"]
        gx = fixture["gx"]
        gy = fixture["gy"]

        expected_reverse = metric_adjoint_np @ y.value
        double_corrected = (
            np.diag(1.0 / gx) @ metric_adjoint_np @ np.diag(gy) @ y.value
        )
        np.testing.assert_allclose(op.apply(x).value, matrix_np @ x.value)
        np.testing.assert_allclose(op.rapply(y).value, expected_reverse)
        assert not np.allclose(op.rapply(y).value, matrix_np.T @ y.value)
        assert not np.allclose(op.rapply(y).value, double_corrected)
        _assert_adjoint_identity(op, x, y)

    def test_method_based_riesz_space_is_accepted(self, numpy_ctx):
        """Spaces exposing ``riesz``/``riesz_inverse`` methods are usable for wrapping."""

        class MethodInnerProduct(sc.InnerProduct):
            def inner(self, ops, x, y):
                return ops.vdot(x, numpy_ctx.asarray([2.0, 5.0]) * y)

        class MethodRieszSpace(sc.DenseCoordinateSpace):
            def __init__(self, ctx):
                super().__init__((2,), ctx, geometry=MethodInnerProduct())
                self.weights = ctx.asarray([2.0, 5.0])

            def _riesz_core(self, x):
                return self.weights * x

            def _riesz_inverse_core(self, x):
                return x / self.weights

        space = MethodRieszSpace(numpy_ctx)
        op = sc.DenseLinOp(
            numpy_ctx.asarray([[1.0, 2.0], [3.0, -1.0]]), space, space, numpy_ctx,
        )
        _assert_adjoint_identity(
            op, space.element(numpy_ctx.asarray([0.25, -1.5])), space.element(numpy_ctx.asarray([2.0, -0.5])),
        )

    def test_convert_preserves_direct_reverse_without_riesz(self, numpy_ctx):
        """Converting a direct matrix-free op keeps the user's reverse callable as-is."""
        new_ctx = sc.Context(sc.NumpyOps(), dtype=np.complex128)
        WeightedVectorSpace = _weighted_space_class()
        domain = WeightedVectorSpace([2.0, 5.0], numpy_ctx)
        codomain = WeightedVectorSpace([3.0, 7.0, 11.0], numpy_ctx)
        matrix = numpy_ctx.asarray([[1.0, -2.0], [0.5, 3.0], [4.0, -1.0]])
        metric_adjoint = numpy_ctx.asarray(
            np.diag([1.0 / 2.0, 1.0 / 5.0])
            @ to_numpy(matrix.T)
            @ np.diag([3.0, 7.0, 11.0])
        )

        def apply(z):
            return matrix @ z

        def rapply(w):
            return metric_adjoint @ w

        op = sc.MatrixFreeLinOp(
            apply, rapply, domain, codomain, numpy_ctx, euclidean_adjoint=False
        )
        converted = op.convert(new_ctx)
        assert converted is not op
        x = converted.domain.element(new_ctx.asarray([0.25, -1.5]))
        y = converted.codomain.element(new_ctx.asarray([2.0, -0.5, 1.25]))

        assert converted.rapply_fn is rapply
        np.testing.assert_allclose(converted.rapply(y).value, rapply(y.value))
        _assert_adjoint_identity(converted, x, y)

    def test_convert_preserves_batched_reverse(self, numpy_ctx):
        """``from_coordinate_adjoint`` with a batched coordinate adjoint survives ``convert``."""
        new_ctx = sc.Context(sc.NumpyOps(), dtype=np.complex128)
        WeightedVectorSpace = _weighted_space_class()
        domain = WeightedVectorSpace([2.0, 5.0], numpy_ctx)
        codomain = WeightedVectorSpace([3.0, 7.0, 11.0], numpy_ctx)
        matrix = numpy_ctx.asarray([[1.0, -2.0], [0.5, 3.0], [4.0, -1.0]])
        calls = {"rvapply": 0}

        def rvapply(ws):
            calls["rvapply"] += 1
            return ws @ matrix

        op = sc.MatrixFreeLinOp.from_coordinate_adjoint(
            lambda z: matrix @ z,
            lambda w: matrix.T @ w,
            domain,
            codomain,
            numpy_ctx,
            coordinate_rvapply=rvapply,
        )
        converted = op.convert(new_ctx)
        assert converted is not op
        ys = new_ctx.asarray([[2.0, -0.5, 1.25], [-1.0, 3.0, 0.75]])
        expected = np.stack([converted.rapply(converted.codomain.element(y)).value for y in ys])

        np.testing.assert_allclose(converted.rvapply(converted.codomain.stacked(2).element(ys)).value, expected)
        assert calls["rvapply"] == 1

    def test_convert_without_rvapply_uses_fallback(self, numpy_ctx):
        """When no batched coordinate adjoint is given, ``rvapply_fn`` stays ``None``."""
        new_ctx = sc.Context(sc.NumpyOps(), dtype=np.complex128)
        WeightedVectorSpace = _weighted_space_class()
        domain = WeightedVectorSpace([2.0, 5.0], numpy_ctx)
        codomain = WeightedVectorSpace([3.0, 7.0, 11.0], numpy_ctx)
        matrix = numpy_ctx.asarray([[1.0, -2.0], [0.5, 3.0], [4.0, -1.0]])
        op = sc.MatrixFreeLinOp.from_coordinate_adjoint(
            lambda z: matrix @ z, lambda w: matrix.T @ w, domain, codomain, numpy_ctx,
        )
        converted = op.convert(new_ctx)
        assert converted is not op
        ys = new_ctx.asarray([[2.0, -0.5, 1.25], [-1.0, 3.0, 0.75]])
        expected = np.stack([converted.rapply(converted.codomain.element(y)).value for y in ys])

        assert op.rvapply_fn is None
        assert converted.rvapply_fn is None
        np.testing.assert_allclose(converted.rvapply(converted.codomain.stacked(2).element(ys)).value, expected)


# ===========================================================================
# Algebra class hierarchy and check-policy independence
# (folded from test_algebra_linop.py)
# ===========================================================================
class TestAlgebraClassHierarchy:
    def _op(self, ctx, check_level=None):
        X = sc.DenseCoordinateSpace((2,), ctx, check_level=check_level)
        return sc.DenseLinOp(
            ctx.asarray([[1.0, 2.0], [3.0, 4.0]]), X, X, ctx, check_level=check_level,
        )

    def test_no_adjoint_linop_symbol_exported(self):
        """There is no public ``AdjointLinOp``; ``A.H`` returns the private view."""
        assert not hasattr(sc, "AdjointLinOp")

    def test_instances_are_linops(self, numpy_ctx):
        A = self._op(numpy_ctx)
        assert isinstance(2.0 * A, sc.LinOp)
        assert isinstance(A + A, sc.LinOp)
        assert isinstance(A @ A, sc.LinOp)
        assert isinstance(A.H, sc.LinOp)
        assert isinstance(sc.ZeroLinOp(A.domain, A.codomain, A.ctx), sc.LinOp)
        assert isinstance(sc.IdentityLinOp(A.domain, A.ctx), sc.LinOp)
        assert isinstance(
            sc.MatrixFreeLinOp(A._apply_core, A._rapply_core, A.domain, A.codomain, A.ctx), sc.LinOp,
        )

    def test_classes_subclass_linop(self):
        assert issubclass(sc.ScaledLinOp, sc.LinOp)
        assert issubclass(sc.SumLinOp, sc.LinOp)
        assert issubclass(sc.ComposedLinOp, sc.LinOp)
        assert issubclass(sc.ZeroLinOp, sc.LinOp)
        assert issubclass(sc.IdentityLinOp, sc.LinOp)
        assert issubclass(sc.MatrixFreeLinOp, sc.LinOp)

    def test_checks_mismatch_does_not_block_algebra(self, numpy_ctx):
        """Operands with differing ``check_level`` still combine (dtype matches)."""
        A = self._op(numpy_ctx, check_level="standard")
        B = self._op(numpy_ctx, check_level="none")
        assert (A.check_level, B.check_level) == ("standard", "none")
        assert isinstance(A + B, sc.SumLinOp)
        assert isinstance(A @ B, sc.ComposedLinOp)


# ===========================================================================
# ScaledLinOp / SumLinOp batched dispatch (folded from test_algebra.py)
# ===========================================================================
class TestScaledBatchedDispatch:
    def test_scaled_paths_use_space_scale_and_scale_batch(self, numpy_ctx):
        """``apply``/``rapply``/``vapply``/``rvapply`` route through the space scale helpers.

        The non-batched forward/adjoint paths run on the fused core
        (``_scale_core``): ``ScaledLinOp.apply`` validates its input once at the
        boundary and then scales via the check-free core helper rather than the
        ``@checked_method``-wrapped ``scale`` (which would re-validate the same
        element). The batched paths route through ``scale_batch``.
        """

        class CountingVectorSpace(sc.DenseCoordinateSpace):
            def __init__(self, shape, ctx, counter):
                self.counter = counter
                super().__init__(shape, ctx)

            def _scale_core(self, a, x):
                self.counter["scale_core"] += 1
                return super()._scale_core(a, x)

            def _scale_batch_core(self, a, x):
                self.counter["scale_batch"] += 1
                return super()._scale_batch_core(a, x)

            def _convert(self, new_ctx):
                return CountingVectorSpace(self.shape, new_ctx, self.counter)

        domain_counter = {"scale_core": 0, "scale_batch": 0}
        codomain_counter = {"scale_core": 0, "scale_batch": 0}
        X = CountingVectorSpace((2,), numpy_ctx, domain_counter)
        Y = CountingVectorSpace((2,), numpy_ctx, codomain_counter)
        A = sc.DenseLinOp(numpy_ctx.asarray([[1.0, 2.0], [3.0, -1.0]]), X, Y, numpy_ctx)
        op = 3.0 * A
        Y.scale = lambda *args: pytest.fail("unexpected public scale call")

        op.apply(X.element(numpy_ctx.asarray([1.0, -2.0])))
        # Fused core scale on the codomain; no redundant checked ``scale``.
        assert codomain_counter["scale_core"] == 1
        assert domain_counter["scale_core"] == 0

        op.rapply(Y.element(numpy_ctx.asarray([0.5, 4.0])))
        assert domain_counter["scale_core"] == 1

        op.vapply(X.stacked(2).element(numpy_ctx.asarray([[1.0, -2.0], [0.5, 4.0]])))
        assert codomain_counter["scale_batch"] == 1

        op.rvapply(Y.stacked(2).element(numpy_ctx.asarray([[0.5, 4.0], [3.0, -1.0]])))
        assert domain_counter["scale_batch"] == 1


class TestSumBatchedDispatch:
    def test_batched_accumulation_uses_space_add_batch(self, numpy_ctx):
        """``vapply``/``rvapply`` accumulate via the space ``add_batch`` helper."""

        class CountingVectorSpace(sc.DenseCoordinateSpace):
            def __init__(self, shape, ctx, counter):
                self.counter = counter
                super().__init__(shape, ctx)

            def _add_batch_core(self, x, y):
                self.counter["calls"] += 1
                return super()._add_batch_core(x, y)

            def _convert(self, new_ctx):
                return CountingVectorSpace(self.shape, new_ctx, self.counter)

        domain_counter = {"calls": 0}
        codomain_counter = {"calls": 0}
        X = CountingVectorSpace((2,), numpy_ctx, domain_counter)
        Y = CountingVectorSpace((2,), numpy_ctx, codomain_counter)
        A = sc.DenseLinOp(numpy_ctx.asarray([[1.0, 2.0], [3.0, -1.0]]), X, Y, numpy_ctx)
        B = sc.DenseLinOp(numpy_ctx.asarray([[0.5, -4.0], [2.0, 5.0]]), X, Y, numpy_ctx)
        op = A + B

        op.vapply(X.stacked(2).element(numpy_ctx.asarray([[1.0, 2.0], [-1.0, 0.5]])))
        assert codomain_counter["calls"] == 1
        assert domain_counter["calls"] == 0

        op.rvapply(Y.stacked(2).element(numpy_ctx.asarray([[5.0, -2.0], [0.5, -1.0]])))
        assert domain_counter["calls"] == 1


# ===========================================================================
# Python ``sum()`` builtin over LinOps (folded from test_algebra.py)
# ===========================================================================
class TestPythonSumBuiltin:
    def test_sum_starts_from_zero_and_accumulates(self, numpy_ctx):
        """``sum([...])`` works because ``0 + A`` returns ``A`` (``__radd__``)."""
        X = sc.DenseCoordinateSpace((2,), numpy_ctx)
        A = sc.DenseLinOp(numpy_ctx.asarray([[1.0, 2.0], [3.0, 4.0]]), X, X, numpy_ctx)
        B = sc.DenseLinOp(numpy_ctx.asarray([[0.5, 1.0], [1.5, 2.0]]), X, X, numpy_ctx)
        C = sc.DenseLinOp(numpy_ctx.asarray([[-2.0, -4.0], [-6.0, -8.0]]), X, X, numpy_ctx)
        x = X.element(numpy_ctx.asarray([2.0, -1.0]))

        op = sum([A, B, C])
        expected = to_numpy(A.apply(x).value) + to_numpy(B.apply(x).value) + to_numpy(C.apply(x).value)
        np.testing.assert_allclose(to_numpy(op.apply(x).value), expected)

    def test_zero_plus_op_is_op(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((2,), numpy_ctx)
        A = sc.DenseLinOp(numpy_ctx.asarray([[1.0, 2.0], [3.0, 4.0]]), X, X, numpy_ctx)
        assert 0 + A is A


# ===========================================================================
# MatrixFreeLinOp vapply callback vs fallback (folded from test_batched_lifting.py)
# ===========================================================================
class TestMatrixFreeBatchedCallbacks:
    def test_vapply_rvapply_use_callbacks_when_supplied(self, numpy_ctx):
        """Supplied batched callbacks are used; counters confirm exactly one call each."""
        dom = sc.DenseCoordinateSpace((2,), numpy_ctx)
        cod = sc.DenseCoordinateSpace((3,), numpy_ctx)
        matrix = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        calls = {"vapply": 0, "rvapply": 0}

        def apply(x):
            return numpy_ctx.asarray(matrix @ np.asarray(x))

        def rapply(y):
            return numpy_ctx.asarray(matrix.T @ np.asarray(y))

        def vapply(xs):
            calls["vapply"] += 1
            return numpy_ctx.asarray(np.asarray(xs) @ matrix.T)

        def rvapply(ys):
            calls["rvapply"] += 1
            return numpy_ctx.asarray(np.asarray(ys) @ matrix)

        op = sc.MatrixFreeLinOp(apply, rapply, dom, cod, numpy_ctx, vapply, rvapply)
        xs = numpy_ctx.asarray([[7.0, 8.0], [1.0, -1.0]])
        ys = numpy_ctx.asarray([[1.0, -1.0, 2.0], [0.0, 3.0, -2.0]])

        expected_v = np.stack([to_numpy(op.apply(dom.element(x)).value) for x in xs], axis=0)
        expected_rv = np.stack([to_numpy(op.rapply(cod.element(y)).value) for y in ys], axis=0)
        np.testing.assert_allclose(to_numpy(op.vapply(dom.stacked(2).element(xs)).value), expected_v)
        np.testing.assert_allclose(to_numpy(op.rvapply(cod.stacked(2).element(ys)).value), expected_rv)
        assert calls == {"vapply": 1, "rvapply": 1}

    def test_vapply_rvapply_fall_back_when_callbacks_absent(self, numpy_ctx):
        """Without batched callbacks, fallback batching matches a scalar loop."""
        dom = sc.DenseCoordinateSpace((2,), numpy_ctx)
        cod = sc.DenseCoordinateSpace((3,), numpy_ctx)
        matrix = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

        op = sc.MatrixFreeLinOp(
            lambda x: numpy_ctx.asarray(matrix @ np.asarray(x)),
            lambda y: numpy_ctx.asarray(matrix.T @ np.asarray(y)),
            dom,
            cod,
            numpy_ctx,
        )
        xs = numpy_ctx.asarray([[7.0, 8.0], [1.0, -1.0]])
        ys = numpy_ctx.asarray([[1.0, -1.0, 2.0], [0.0, 3.0, -2.0]])

        expected_v = np.stack([to_numpy(op.apply(dom.element(x)).value) for x in xs], axis=0)
        expected_rv = np.stack([to_numpy(op.rapply(cod.element(y)).value) for y in ys], axis=0)
        np.testing.assert_allclose(to_numpy(op.vapply(dom.stacked(2).element(xs)).value), expected_v)
        np.testing.assert_allclose(to_numpy(op.rvapply(cod.stacked(2).element(ys)).value), expected_rv)


# ===========================================================================
# Cross-backend complex adjoint identity for all 7 algebra cases
# (folded from test_algebra.py)
# ===========================================================================
_ALGEBRA_CASE_IDS = ["scaled", "sum", "composed", "zero", "identity", "matrix_free", "adjoint"]


def _backend_complex_params():
    params = [pytest.param("numpy", np.complex128, id="numpy")]
    if has_jax():
        params.append(pytest.param("jax", jax_complex_dtype(), id="jax"))
    if has_torch():
        params.append(pytest.param("torch", torch_complex_dtype(), id="torch"))
    return params


def _ops_for_backend(name):
    if name == "numpy":
        return sc.NumpyOps()
    if name == "jax":
        return sc.JaxOps()
    if name == "torch":
        return sc.TorchOps()
    raise ValueError(f"Unknown backend {name!r}.")


class TestCrossBackendAlgebraAdjointIdentity:
    @pytest.mark.parametrize("backend_name, dtype", _backend_complex_params())
    @pytest.mark.parametrize("case_index", range(7), ids=_ALGEBRA_CASE_IDS)
    def test_complex_adjoint_identity(self, backend_name, dtype, case_index):
        ctx = sc.Context(_ops_for_backend(backend_name), dtype=dtype)
        op, x, y = _algebra_cases(ctx)[case_index]
        lhs = ctx.ops.vdot(op.apply(x).value, y.value)
        rhs = ctx.ops.vdot(x.value, op.rapply(y).value)
        np.testing.assert_allclose(to_numpy(lhs), to_numpy(rhs), rtol=1e-6, atol=1e-6)


# ===========================================================================
# jax pytree round-trip and jit for algebra expressions
# (folded from test_algebra.py)
# ===========================================================================
@pytest.mark.skipif(not has_jax(), reason="jax is not installed")
class TestJaxAlgebra:
    @pytest.mark.parametrize("case_index", range(7), ids=_ALGEBRA_CASE_IDS)
    def test_pytree_roundtrip_for_algebra_classes(self, case_index, numpy_complex_ctx):
        import jax

        op, _, _ = _algebra_cases(numpy_complex_ctx)[case_index]
        leaves, treedef = jax.tree.flatten(op)
        rebuilt = jax.tree.unflatten(treedef, leaves)
        assert rebuilt == op

    def test_jit_algebra_expression_matches_eager(self):
        import jax

        from tests._helpers import jax_real_dtype

        ctx = sc.Context(sc.JaxOps(), dtype=jax_real_dtype())
        with sc.use_check_level("none"):
            X = sc.DenseCoordinateSpace((2,), ctx)
            Y = sc.DenseCoordinateSpace((3,), ctx)
            A = sc.DenseLinOp(
                ctx.asarray([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), X, Y, ctx,
            )
            B = sc.DenseLinOp(
                ctx.asarray([[0.5, -1.0], [2.0, 1.0], [-0.5, 3.0]]), X, Y, ctx,
            )
            C = sc.DenseLinOp(ctx.asarray([[2.0, -1.0], [0.25, 1.5]]), X, X, ctx)
        expr = (2 * A + B) @ C
        assert expr.check_level == "none"
        x = X.element(ctx.asarray([1.0, -2.0]))

        apply_jit = jax.jit(lambda op, z: op.apply(z))
        np.testing.assert_allclose(
            to_numpy(apply_jit(expr, x).value), to_numpy(expr.apply(x).value),
        )


@pytest.mark.regression("torch-batched-membership")
@pytest.mark.covers("MatrixFreeLinOp.vapply", "MatrixFreeLinOp.rvapply")
def test_torch_matrix_free_hermitian_identity_on_a_batch():
    torch = pytest.importorskip("torch")
    ctx = sc.Context(sc.TorchOps(), torch.complex128)
    H = sc.HermitianSpace(2, ctx=ctx)
    A = sc.MatrixFreeLinOp(lambda x: x, lambda x: x, H, H)
    hs = H.stacked(2).element(ctx.asarray([[[1, 0], [0, 2]], [[0, 1j], [-1j, 0]]]))
    torch.testing.assert_close(A.vapply(hs).value, hs.value)
    torch.testing.assert_close(A.rvapply(hs).value, hs.value)


@pytest.mark.regression("zero-map-tree-batching")
@pytest.mark.covers("ZeroLinOp.vapply", "ZeroLinOp.rvapply")
def test_zero_map_preserves_dictionary_keys_and_batch_axes(numpy_ctx):
    X = sc.DenseCoordinateSpace((2,), numpy_ctx)
    T = sc.TreeSpace.from_template({"a": 0, "b": 0}, (X, X))
    Z = 0 * sc.IdentityLinOp(T)
    xs = {"a": np.arange(6.).reshape(3, 2), "b": np.ones((3, 2))}
    for apply in (Z.vapply, Z.rvapply):
        out = apply(T.stacked(3).element(xs))
        assert out.space == T.stacked(3)
        assert out.value.keys() == xs.keys()
        for value in out.value.values():
            np.testing.assert_array_equal(value, np.zeros((3, 2)))
