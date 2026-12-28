"""``OperatorInnerProduct``: an operator-valued metric <x, y> = <x, M y>_E."""
import numpy as np
import pytest

import spacecore as sc

N = 4


@pytest.fixture
def ctx():
    return sc.Context(sc.NumpyOps(), dtype=np.float64)


def _spd(seed=0, n=N):
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((n, n))
    return G @ G.T + n * np.eye(n)


def _metric_space(ctx, M_np, inverse=True):
    E = sc.DenseCoordinateSpace((N,), ctx)
    M = sc.DenseLinOp(ctx.asarray(M_np), E, E, ctx)
    M_inv = sc.DenseLinOp(ctx.asarray(np.linalg.inv(M_np)), E, E, ctx) if inverse else None
    return sc.DenseCoordinateSpace((N,), ctx, geometry=sc.OperatorInnerProduct(M, M_inv))


def test_inner_and_riesz_maps(ctx):
    M_np = _spd()
    X = _metric_space(ctx, M_np)
    x, y = np.arange(1., N + 1), np.linspace(-1, 2, N)
    ex, ey = X.element(x), X.element(y)
    np.testing.assert_allclose(X.inner(ex, ey), x @ M_np @ y)
    np.testing.assert_allclose(X.riesz(ex), M_np @ x)
    np.testing.assert_allclose(X.riesz_inverse(X.riesz(ex)).value, x)
    np.testing.assert_allclose(X.norm(ex), np.sqrt(x @ M_np @ x))


def test_diagonal_metric_matches_weighted_geometry(ctx):
    w = np.array([2., 5., 11., 3.])
    E = sc.DenseCoordinateSpace((N,), ctx)
    D = sc.DiagonalLinOp(ctx.asarray(w), E, ctx)
    Dinv = sc.DiagonalLinOp(ctx.asarray(1 / w), E, ctx)
    X = sc.DenseCoordinateSpace((N,), ctx, geometry=sc.OperatorInnerProduct(D, Dinv))
    W = sc.DenseCoordinateSpace((N,), ctx, geometry=sc.WeightedInnerProduct(ctx.asarray(w)))
    A = np.random.default_rng(1).standard_normal((N, N))
    y = np.linspace(1, 2, N)
    via_operator = sc.DenseLinOp(ctx.asarray(A), X, X, ctx).rapply(X.element(y))
    via_weights = sc.DenseLinOp(ctx.asarray(A), W, W, ctx).rapply(W.element(y))
    np.testing.assert_allclose(via_operator.value, via_weights.value)


def test_metric_adjoint_identity(ctx):
    X = _metric_space(ctx, _spd(0))
    Y = sc.DenseCoordinateSpace((3,), ctx, geometry=sc.WeightedInnerProduct(ctx.asarray([1., 4., 9.])))
    A = sc.DenseLinOp(ctx.asarray(np.random.default_rng(2).standard_normal((3, N))), X, Y, ctx)
    x, y = X.element(np.arange(1., N + 1)), Y.element(np.array([1., -1., 2.]))
    np.testing.assert_allclose(Y.inner(A.apply(x), y), X.inner(x, A.rapply(y)))


def test_batched_riesz_and_inner_match_rows(ctx):
    M_np = _spd()
    X = _metric_space(ctx, M_np)
    xs = np.random.default_rng(3).standard_normal((5, N))
    S = X.stacked(5)  # a space takes one element; the stack takes the batch
    np.testing.assert_allclose(S.riesz(S.element(xs)), xs @ M_np.T)
    np.testing.assert_allclose(S.riesz_inverse(S.riesz(S.element(xs))).value, xs)


def test_cg_in_the_metric_is_preconditioned_cg(ctx):
    # A = M^{-1} B is self-adjoint in the M-inner product; solving A x = M^{-1} b solves B x = b.
    M_np, B = _spd(0), _spd(5)
    X = _metric_space(ctx, M_np)
    Minv = np.linalg.inv(M_np)
    A = sc.DenseLinOp(ctx.asarray(Minv @ B), X, X, ctx)
    b = np.arange(1., N + 1)
    result = sc.cg(A, X.element(ctx.asarray(Minv @ b)), tol=1e-12)
    np.testing.assert_allclose(result.x.value, np.linalg.solve(B, b), rtol=1e-8)


def test_inexact_inverse_through_cg(ctx):
    M_np = _spd()
    E = sc.DenseCoordinateSpace((N,), ctx)
    M = sc.DenseLinOp(ctx.asarray(M_np), E, E, ctx)
    solve = lambda r: sc.cg(M, E.element(r), tol=1e-12).x.value  # noqa: E731
    M_inv = sc.MatrixFreeLinOp(solve, solve, E, E, ctx)
    X = sc.DenseCoordinateSpace((N,), ctx, geometry=sc.OperatorInnerProduct(M, M_inv))
    x = np.arange(1., N + 1)
    np.testing.assert_allclose(X.riesz_inverse(X.riesz(X.element(x))).value, x, rtol=1e-8)


def test_missing_inverse_is_caught_when_needed(ctx):
    X = _metric_space(ctx, _spd(), inverse=False)
    x = np.arange(1., N + 1)
    np.testing.assert_allclose(X.riesz(X.element(x)), _spd() @ x)
    with pytest.raises(sc.CapabilityError, match="M_inverse"):
        X.riesz_inverse(x)
    # Without an inverse there is no metric adjoint, so matrix-backed operators refuse the space.
    with pytest.raises(TypeError, match="Riesz maps"):
        sc.DenseLinOp(ctx.asarray(np.eye(N)), X, X, ctx)


def test_invalid_metric_operators_are_rejected(ctx):
    E = sc.DenseCoordinateSpace((N,), ctx)
    skew = np.triu(np.ones((N, N)))
    with pytest.raises(ValueError, match="self-adjoint"):
        sc.DenseCoordinateSpace((N,), ctx, geometry=sc.OperatorInnerProduct(
            sc.DenseLinOp(ctx.asarray(skew), E, E, ctx)))
    small = sc.DenseCoordinateSpace((2,), ctx)
    with pytest.raises(ValueError, match="shape"):
        sc.DenseCoordinateSpace((N,), ctx, geometry=sc.OperatorInnerProduct(
            sc.IdentityLinOp(small, ctx)))
    weighted = sc.DenseCoordinateSpace((N,), ctx, geometry=sc.WeightedInnerProduct(ctx.asarray(np.ones(N))))
    with pytest.raises(ValueError, match="Euclidean"):
        sc.DenseCoordinateSpace((N,), ctx, geometry=sc.OperatorInnerProduct(sc.IdentityLinOp(weighted, ctx)))


def test_conversion_and_equality(ctx):
    X = _metric_space(ctx, _spd())
    Y = X.convert(sc.Context(sc.NumpyOps(), dtype=np.float32))
    assert Y.dtype == np.dtype("float32")
    assert Y.geometry.M.dtype == np.dtype("float32")
    assert X == _metric_space(ctx, _spd())
    assert X != _metric_space(ctx, _spd(seed=7))


def test_jit_through_an_operator_metric():
    jax = pytest.importorskip("jax")
    ctx = sc.Context(sc.JaxOps(), dtype=np.float32)
    M_np = _spd().astype(np.float32)
    X = _metric_space(ctx, M_np)
    A = sc.DenseLinOp(ctx.asarray(np.eye(N, dtype=np.float32)), X, X, ctx, check_level="none")
    y = X.element(ctx.asarray(np.arange(1., N + 1, dtype=np.float32)))
    np.testing.assert_allclose(jax.jit(lambda op, v: op.rapply(v))(A, y).value, y.value, rtol=1e-5)


def test_non_positive_metrics_are_caught_when_checks_are_on(ctx):
    E = sc.DenseCoordinateSpace((N,), ctx)
    negative = sc.DenseLinOp(ctx.asarray(-_spd()), E, E, ctx)
    with pytest.raises(ValueError, match="positive definite"):
        sc.DenseCoordinateSpace((N,), ctx, geometry=sc.OperatorInnerProduct(negative))
    # One negative eigenvalue can hide from a single probe; strict finds it.
    indefinite_np = np.diag([5., 4., 3., -1e-3])
    indefinite = sc.DenseLinOp(ctx.asarray(indefinite_np), E, E, ctx)
    sc.DenseCoordinateSpace((N,), ctx, geometry=sc.OperatorInnerProduct(indefinite))  # probe passes
    with pytest.raises(ValueError, match="eigenvalue estimates"):
        sc.DenseCoordinateSpace((N,), ctx, geometry=sc.OperatorInnerProduct(indefinite),
                                check_level="strict")
    sc.DenseCoordinateSpace((N,), ctx, geometry=sc.OperatorInnerProduct(negative), check_level="none")
