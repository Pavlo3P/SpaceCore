"""Solve normal equations on two vector blocks with a shared observation."""
import numpy as np

import spacecore as sc


def test_product_block_solve_matches_dense_normal_equations():
    ctx = sc.Context(sc.NumpyOps(), np.float64)
    X = sc.DenseCoordinateSpace((2,), ctx)
    Y = sc.DenseCoordinateSpace((1,), ctx)
    left = sc.DenseLinOp(ctx.asarray([[1., -2.]]), X, Y)
    right = sc.DenseLinOp(ctx.asarray([[3.]]), Y, Y)
    observation = sc.BlockMatrixLinOp.from_operators((left, right))
    regularizer = sc.BlockDiagonalLinOp((sc.IdentityLinOp(X), 2. * sc.IdentityLinOp(Y)))
    normal = observation.H @ observation + regularizer
    rhs = (ctx.asarray([1., -3.]), ctx.asarray([2.]))
    solution = sc.cg(normal, normal.codomain.element(rhs), tol=1e-12, maxiter=10, check_every=1)

    row = np.array([[1., -2., 3.]])
    expected = np.linalg.solve(row.T @ row + np.diag([1., 1., 2.]), np.concatenate(rhs))
    assert bool(solution.converged)
    assert solution.x.space == normal.domain
    assert isinstance(solution.x.value, tuple)
    np.testing.assert_allclose(solution.x.value[0], expected[:2], atol=1e-12)
    np.testing.assert_allclose(solution.x.value[1], expected[2:], atol=1e-12)
    for actual, target in zip(normal.apply(solution.x).value, rhs, strict=True):
        np.testing.assert_allclose(actual, target, atol=1e-12)
