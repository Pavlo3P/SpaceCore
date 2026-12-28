"""LOBPCG matches dense eigh on every backend, in any metric and space, eager and compiled."""
import numpy as np
import pytest

import spacecore as sc

N, K = 30, 3
RNG = np.random.default_rng(0)
M = RNG.standard_normal((N, N))
M = M + M.T
STARTS = RNG.standard_normal((K, N))
EIGS = np.linalg.eigvalsh(M)


def _problem(ctx, geometry=None):
    X = sc.DenseCoordinateSpace((N,), ctx, geometry=geometry)
    return X, X.stacked(K).element(ctx.asarray(STARTS))


@pytest.mark.parametrize("largest", [False, True])
def test_matches_eigh(numpy_ctx, largest):
    X, X0 = _problem(numpy_ctx)
    r = sc.lobpcg(sc.DenseLinOp(numpy_ctx.asarray(M), X, X, numpy_ctx), X0, largest=largest, max_iter=500, tol=1e-9)
    expected = EIGS[::-1][:K] if largest else EIGS[:K]
    assert r.converged
    np.testing.assert_allclose(r.eigenvalue, expected, atol=1e-10)
    assert r.x.space == X0.space
    V = np.asarray(r.x.value)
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
    def scale(c):
        return (lambda x: {"a": x["a"] * c[: N // 2], "b": x["b"] * c[N // 2:]})
    A = sc.MatrixFreeLinOp(scale(d), scale(d), T, T)
    P = sc.MatrixFreeLinOp(scale(1 / d), scale(1 / d), T, T)
    X0 = T.stacked(K).element({"a": STARTS[:, : N // 2], "b": STARTS[:, N // 2:]})
    plain = sc.lobpcg(A, X0, max_iter=300, tol=1e-9)
    fast = sc.lobpcg(A, X0, preconditioner=P, max_iter=300, tol=1e-9)
    for r in (plain, fast):
        assert r.x.space == X0.space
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
        f = compile_(lambda X0: sc.lobpcg(A, X0, max_iter=300, tol=1e-9))
        result = f(X0)
        assert result.x.space == X0.space
        np.testing.assert_allclose(np.asarray(result.eigenvalue), EIGS[:K], atol=1e-9)


def test_rejects_plainly_invalid_input(numpy_ctx):
    X, X0 = _problem(numpy_ctx)
    A = sc.DenseLinOp(numpy_ctx.asarray(M), X, X, numpy_ctx)
    with pytest.raises(ValueError, match="at least one"):
        sc.lobpcg(A, X.stacked(0).element(np.zeros((0, N))))
    with pytest.raises(sc.SpaceValidationError):
        X.stacked(K).element(np.zeros((K, N + 1)))
    with pytest.raises(sc.SpaceValidationError):
        sc.lobpcg(A, STARTS)
    with pytest.raises(sc.SpaceValidationError):
        sc.lobpcg(A, X.element(STARTS[0]))
    with pytest.raises(ValueError, match="NaN or infinite"):
        sc.lobpcg(A, X.stacked(K).element(np.full((K, N), np.nan)))
    with pytest.raises(TypeError, match="preconditioner"):
        sc.lobpcg(A, X0, preconditioner=4)


def test_cheap_rejects_mixed_copy_counts_in_a_nested_tree(numpy_ctx):
    with sc.use_check_level("cheap"):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        pair = sc.TreeSpace.from_leaf_spaces((X, X))
        T = sc.TreeSpace.from_leaf_spaces((X, pair))
        mixed = sc.TreeSpace.from_leaf_spaces((X.stacked(2), X.stacked(1)))
        owner = sc.TreeSpace.from_leaf_spaces((X.stacked(2), mixed))
        X0 = owner.element((np.ones((2, 3)), (np.ones((2, 3)), np.ones((1, 3)))))
        with pytest.raises(sc.SpaceValidationError):
            sc.lobpcg(sc.IdentityLinOp(T), X0)


@pytest.mark.regression("lobpcg-null-ritz-vector")
def test_nearly_dependent_start_is_not_reported_converged():
    # float32 Gram whitening drops the second direction; the zero vector left in its place has
    # a zero residual and must not count as converged.
    ctx = sc.Context(sc.NumpyOps(), np.float32)
    space = sc.DenseCoordinateSpace((12,), ctx)
    Id = np.eye(12, dtype=np.float32)
    X0 = space.stacked(2).element(np.stack([Id[0], Id[0] + 0.002 * Id[1]]))
    r = sc.lobpcg(sc.IdentityLinOp(space), X0, tol=1e-6)
    norms = np.linalg.norm(r.x.value, axis=1)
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
    r = sc.lobpcg(sc.DenseLinOp(M, X, X, ctx), X.stacked(k).element(starts.T), tol=1e-9, max_iter=100)
    V = r.x.value.T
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
    r = sc.lobpcg(A, X.stacked(k).element(starts.T), tol=tol, max_iter=160)
    fresh = max(np.linalg.norm(M @ x - t * x) for x, t in zip(r.x.value, r.eigenvalue))
    assert not r.converged or fresh <= 2 * tol


def test_native_elements_without_coordinates():
    # X0 is an element of PairSpace.stacked(k): a Pair whose leaves carry the copy axis.
    from tests.linalg.test_native_krylov import Pair, PairSpace

    w = np.array([2.0, 1.0, 1.0])
    S = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 0.2], [0.0, 0.2, 4.0]])
    entries = S / w[:, None]  # self-adjoint in the weighted metric of PairSpace
    expected = np.linalg.eigvalsh(S / np.sqrt(w[:, None] * w[None, :]))[:1]
    runs = [("numpy", None)]
    jax = None
    try:
        import jax
        jax.config.update("jax_enable_x64", True)
        runs.append(("jax", jax.jit))
    except ImportError:
        pass
    for name, compile_ in runs:
        ctx = sc.Context(sc.NumpyOps() if name == "numpy" else sc.JaxOps(), np.float64)
        X = PairSpace(ctx)
        E = ctx.asarray(entries)
        def apply(x):
            return Pair(E[0, 0] * x.head + E[0, 1:] @ x.tail, E[1:, 0] * x.head + E[1:, 1:] @ x.tail)
        A = sc.MatrixFreeLinOp(apply, apply, X, X, ctx, euclidean_adjoint=False)
        X0 = X.stacked(1).element(Pair(ctx.asarray([1.0]), ctx.asarray([[0.3, -0.5]])))
        def solve(X0):
            return sc.lobpcg(A, X0, tol=1e-10, max_iter=50)
        r = (compile_ or (lambda f: f))(solve)(X0)
        assert r.x.space == X0.space and isinstance(r.x.value, Pair)
        np.testing.assert_allclose(np.asarray(r.eigenvalue), expected, atol=1e-9)


def test_complex_eigenlines_are_not_doubled(numpy_ctx):
    # Complex coefficients on a complex coordinate space: x and 1j*x no longer take two slots.
    rng = np.random.default_rng(1)
    H = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    H = H + H.conj().T
    ctx = sc.Context(sc.NumpyOps(), np.complex128)
    X = sc.DenseCoordinateSpace((8,), ctx)
    X0 = X.stacked(2).element(ctx.asarray(rng.normal(size=(2, 8)) + 1j * rng.normal(size=(2, 8))))
    r = sc.lobpcg(sc.DenseLinOp(ctx.asarray(H), X, X, ctx), X0, tol=1e-9, max_iter=300)
    assert r.converged
    np.testing.assert_allclose(r.eigenvalue, np.linalg.eigvalsh(H)[:2], atol=1e-8)


@pytest.mark.regression("stacked-bound-tree-block")
@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_block_bound_to_the_stacked_tree(backend):
    # A.domain.stacked(k).element(raw) used to raise "bound to a different TreeSpace".
    if backend == "numpy":
        ctx, compile_ = sc.Context(sc.NumpyOps(), np.float64), lambda f: f
    elif backend == "jax":
        jax = pytest.importorskip("jax")
        jax.config.update("jax_enable_x64", True)
        ctx, compile_ = sc.Context(sc.JaxOps(), np.float64), jax.jit
    else:
        torch = pytest.importorskip("torch")
        ctx, compile_ = sc.Context(sc.TorchOps(), torch.float64), lambda f: torch.compile(f, fullgraph=True)
    leaf = sc.DenseCoordinateSpace((3,), ctx)
    T = sc.TreeSpace.from_template((0, 0), [leaf, leaf])
    d = ctx.asarray([1.0, 4.0, 6.0, 2.0, 5.0, 7.0])
    def act(x):
        return (x[0] * d[:3], x[1] * d[3:])
    A = sc.MatrixFreeLinOp(act, act, T, T, ctx)
    rng = np.random.default_rng(1)
    X0 = T.stacked(2).element((ctx.asarray(rng.normal(size=(2, 3))), ctx.asarray(rng.normal(size=(2, 3)))))
    r = compile_(lambda X0: sc.lobpcg(A, X0, tol=1e-10, max_iter=100))(X0)
    np.testing.assert_allclose(np.asarray(r.eigenvalue), [1.0, 2.0], atol=1e-9)
    assert r.x.space == T.stacked(2)  # the block comes back bound to the stack, not to T


@pytest.mark.regression("lobpcg-already-stacked-domain")
def test_domain_that_is_already_a_stack():
    # X0 in X.stacked(2) for X = R^3.stacked(2) has shape (2, 2, 3), not folded (4, 3).
    ctx = sc.Context(sc.NumpyOps(), np.float64)
    X = sc.DenseCoordinateSpace((3,), ctx).stacked(2)
    d = np.array([[1.0, 4.0, 6.0], [2.0, 5.0, 7.0]])
    A = sc.MatrixFreeLinOp(lambda x: x * d, lambda x: x * d, X, X, ctx)
    # A member of X already has a copy axis, but lacks the extra block axis.
    with pytest.raises(sc.SpaceValidationError):
        sc.lobpcg(A, X.element(d))
    X0 = X.stacked(2).element(np.random.default_rng(3).normal(size=(2, 2, 3)))
    r = sc.lobpcg(A, X0, tol=1e-10, max_iter=100)
    np.testing.assert_allclose(np.sort(r.eigenvalue), [1.0, 2.0], atol=1e-9)
    assert r.x.space == X0.space and r.x.value.shape == (2, 2, 3)
