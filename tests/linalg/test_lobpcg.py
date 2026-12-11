"""LOBPCG matches dense eigh on every backend, in any metric and space, eager and compiled."""
import numpy as np
import pytest

import spacecore as sc

N, K = 30, 3
RNG = np.random.default_rng(0)
M = RNG.standard_normal((N, N))
M = M + M.T
STARTS = [RNG.standard_normal(N) for _ in range(K)]
EIGS = np.linalg.eigvalsh(M)


def _problem(ctx, geometry=None):
    X = sc.DenseCoordinateSpace((N,), ctx, geometry=geometry)
    return X, [ctx.asarray(x) for x in STARTS]


@pytest.mark.parametrize("largest", [False, True])
def test_matches_eigh(numpy_ctx, largest):
    X, X0 = _problem(numpy_ctx)
    r = sc.lobpcg(sc.DenseLinOp(numpy_ctx.asarray(M), X, X, numpy_ctx), X0, largest=largest, max_iter=500, tol=1e-9)
    expected = EIGS[::-1][:K] if largest else EIGS[:K]
    assert r.converged
    np.testing.assert_allclose(r.eigenvalue, expected, atol=1e-10)
    V = np.stack(r.x)
    np.testing.assert_allclose(V @ V.T, np.eye(K), atol=1e-12)


def test_weighted_metric_solves_the_generalized_problem(numpy_ctx):
    # A = W^{-1} M is self-adjoint in the W-weighted metric; its eigenvalues solve M v = lam W v.
    w = RNG.uniform(0.5, 2.0, N)
    X, X0 = _problem(numpy_ctx, sc.WeightedInnerProduct(numpy_ctx.asarray(w)))
    r = sc.lobpcg(sc.DenseLinOp(numpy_ctx.asarray(M / w[:, None]), X, X, numpy_ctx), X0, max_iter=500, tol=1e-9)
    expected = np.linalg.eigvalsh(M / np.sqrt(w)[:, None] / np.sqrt(w)[None, :])[:K]
    np.testing.assert_allclose(r.eigenvalue, expected, atol=1e-9)


def test_preconditioner_on_a_tree_space(numpy_ctx):
    leaf = sc.DenseCoordinateSpace((N // 2,), numpy_ctx)
    T = sc.TreeSpace.from_template({"a": 0, "b": 0}, [leaf, leaf])
    d = np.linspace(1.0, 100.0, N)
    scale = lambda c: (lambda x: {"a": x["a"] * c[: N // 2], "b": x["b"] * c[N // 2:]})
    A = sc.MatrixFreeLinOp(scale(d), scale(d), T, T)
    P = sc.MatrixFreeLinOp(scale(1 / d), scale(1 / d), T, T)
    X0 = [{"a": numpy_ctx.asarray(x[: N // 2]), "b": numpy_ctx.asarray(x[N // 2:])} for x in STARTS]
    plain = sc.lobpcg(A, X0, max_iter=300, tol=1e-9)
    fast = sc.lobpcg(A, X0, preconditioner=P, max_iter=300, tol=1e-9)
    for r in (plain, fast):
        np.testing.assert_allclose(r.eigenvalue, d[:K], atol=1e-9)
    assert fast.num_iters < plain.num_iters


def test_compiles_on_jax_and_torch():
    for name in ("jax", "torch"):
        mod = pytest.importorskip(name)
        if name == "jax":
            mod.config.update("jax_enable_x64", True)
            ctx, compile_ = sc.Context(sc.JaxOps(), np.float64), mod.jit
        else:
            ctx, compile_ = sc.Context(sc.TorchOps(), mod.float64), lambda f: mod.compile(f, fullgraph=True)
        X, X0 = _problem(ctx)
        A = sc.DenseLinOp(ctx.asarray(M), X, X, ctx)
        f = compile_(lambda *xs: sc.lobpcg(A, xs, max_iter=300, tol=1e-9).eigenvalue)
        np.testing.assert_allclose(np.asarray(f(*X0)), EIGS[:K], atol=1e-9)


def test_rejects_plainly_invalid_input(numpy_ctx):
    X, X0 = _problem(numpy_ctx)
    A = sc.DenseLinOp(numpy_ctx.asarray(M), X, X, numpy_ctx)
    with pytest.raises(ValueError, match="at least one"):
        sc.lobpcg(A, [])
    with pytest.raises(TypeError, match="preconditioner"):
        sc.lobpcg(A, X0, preconditioner=4)


@pytest.mark.regression("lobpcg-null-ritz-vector")
def test_nearly_dependent_start_is_not_reported_converged():
    # float32 Gram whitening drops the second direction; the zero vector left in its place has
    # a zero residual and must not count as converged.
    ctx = sc.Context(sc.NumpyOps(), np.float32)
    space = sc.DenseCoordinateSpace((12,), ctx)
    I = np.eye(12, dtype=np.float32)
    r = sc.lobpcg(sc.IdentityLinOp(space), (ctx.asarray(I[0]), ctx.asarray(I[0] + 0.002 * I[1])), tol=1e-6)
    norms = np.linalg.norm(np.stack(r.x), axis=1)
    assert bool(r.converged) == bool(np.all(np.abs(norms - 1) < 1e-3))


@pytest.mark.regression("lobpcg-search-direction-drift")
@pytest.mark.parametrize("seed", [417, 0, 3])
def test_clustered_spectrum_converges_with_true_residuals(seed):
    # A cluster of five eigenvalues 1e-5 apart with 3k = 15 of n = 16: images of P updated by
    # linear combination drifted to a -2.6e32 Ritz value; fresh images converge.
    rng = np.random.default_rng(seed)
    n, k = 16, 5
    Q = np.linalg.qr(rng.normal(size=(n, n)))[0]
    ev = np.r_[0.75 + np.arange(k) * 1e-5, np.linspace(1.75, 5.75, n - k)]
    M = (Q * ev) @ Q.T
    M = (M + M.T) / 2
    ctx = sc.Context(sc.NumpyOps(), np.float64)
    X = sc.DenseCoordinateSpace((n,), ctx)
    starts = np.linalg.qr(rng.normal(size=(n, k)))[0]
    r = sc.lobpcg(sc.DenseLinOp(M, X, X, ctx), tuple(starts.T), tol=1e-9, max_iter=100)
    V = np.stack(r.x, axis=1)
    assert r.converged
    assert np.linalg.norm(M @ V - V * r.eigenvalue, axis=0).max() < 1e-8
    np.testing.assert_allclose(r.eigenvalue, ev[:k], atol=1e-9)


@pytest.mark.regression("lobpcg-search-direction-drift")
def test_reported_residuals_hold_for_the_returned_vectors():
    # float32, spectrum shifted to 256: a Ritz image kept by recurrence certified vectors whose
    # fresh residual was 5.6x the tolerance.
    rng = np.random.default_rng(9)
    n, k = 22, 2
    Q = np.linalg.qr(rng.normal(size=(n, n)))[0]
    M = ((Q * (256 + np.linspace(0.2, 4, n))) @ Q.T).astype(np.float32)
    M = (M + M.T) / 2
    starts = np.linalg.qr(rng.normal(size=(n, k)))[0].astype(np.float32)
    ctx = sc.Context(sc.NumpyOps(), np.float32)
    X = sc.DenseCoordinateSpace((n,), ctx)
    A = sc.DenseLinOp(M, X, X, ctx)
    tol = float(2 * 260 * np.finfo(np.float32).eps)
    r = sc.lobpcg(A, tuple(starts.T), tol=tol, max_iter=160)
    fresh = max(float(X.norm(A.apply(x) - t * x)) for x, t in zip(r.x, r.eigenvalue))
    assert not r.converged or fresh <= 2 * tol
