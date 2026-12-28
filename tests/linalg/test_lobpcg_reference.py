"""Check the public LOBPCG result against a generalized eigenproblem in coordinates."""
import numpy as np
import pytest
import scipy.linalg as la
from scipy.sparse.linalg import lobpcg as scipy_lobpcg

import spacecore as sc
from tests._helpers import to_numpy
from tests.linalg._helpers import backend_params, make_ctx


@pytest.mark.covers("lobpcg")
@pytest.mark.parametrize("backend_name,dtype", backend_params())
def test_preconditioned_weighted_tree_against_scipy(backend_name, dtype):
    ctx = make_ctx(backend_name, dtype)
    rng = np.random.default_rng(83)
    blocks, preconds, stiffness, weights = {}, {}, [], []
    for label, first in (("u", 1.0), ("v", 1.0002)):
        w = rng.uniform(0.5, 2.0, 9)
        Q = np.linalg.qr(rng.normal(size=(9, 9)))[0]
        spectrum = np.r_[first, np.linspace(3.0, 7.0, 8)]
        root = np.sqrt(w)
        K = (root[:, None] * Q * spectrum) @ (Q.T * root[None, :])
        leaf = sc.DenseCoordinateSpace((9,), ctx, geometry=sc.WeightedInnerProduct(ctx.asarray(w)))
        blocks[label] = sc.DenseLinOp(ctx.asarray(K / w[:, None]), leaf, leaf)
        preconds[label] = sc.DiagonalLinOp(ctx.asarray(w / K.diagonal()), leaf)
        stiffness.append(K)
        weights.append(w)

    A, P = sc.BlockDiagonalLinOp(blocks), sc.BlockDiagonalLinOp(preconds)
    K, w = la.block_diag(*stiffness), np.concatenate(weights)
    start = rng.normal(size=(len(w), 2))
    starts = A.domain.stacked(2).element({"u": ctx.asarray(start.T[:, :9]), "v": ctx.asarray(start.T[:, 9:])})
    reference, _ = scipy_lobpcg(K, start, B=np.diag(w), M=np.diag(1 / K.diagonal()),
                                largest=False, tol=1e-10, maxiter=120)
    np.testing.assert_allclose(reference, la.eigh(K, np.diag(w), eigvals_only=True)[:2], atol=1e-10, rtol=0)

    def solve(xs):
        return sc.lobpcg(A, xs, preconditioner=P, tol=3e-5, max_iter=100)

    runs = [solve]
    if backend_name == "jax":
        import jax
        runs.append(jax.jit(solve))
    elif backend_name == "torch":
        import torch
        runs.append(torch.compile(solve, fullgraph=True))
    for run in runs:
        result = run(starts)
        assert result.x.space == starts.space
        vectors = result.x.value
        V = np.concatenate([to_numpy(vectors["u"]), to_numpy(vectors["v"])], axis=1).T
        theta = to_numpy(result.eigenvalue)
        assert bool(to_numpy(result.converged))
        np.testing.assert_allclose(theta, reference, atol=5e-6, rtol=0)
        np.testing.assert_allclose(V.T @ (w[:, None] * V), np.eye(2), atol=3e-6, rtol=0)
        residuals = np.linalg.norm((K @ V - w[:, None] * V * theta) / np.sqrt(w[:, None]), axis=0)
        np.testing.assert_allclose(to_numpy(result.residual_norm), residuals, atol=6e-6, rtol=0)
        assert max(residuals) < 4e-5
