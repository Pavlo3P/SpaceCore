"""Plainly invalid solver parameters and complex zeros are caught at entry with a named error."""
import numpy as np
import pytest

import spacecore as sc


def _identity():
    ctx = sc.Context(sc.NumpyOps(), np.float64)
    X = sc.DenseCoordinateSpace((2,), ctx, check_level="standard")
    return sc.IdentityLinOp(X), ctx.asarray([1.0, 2.0])


@pytest.mark.regression("solver-invalid-tolerances")
@pytest.mark.parametrize("tol, error", [(1j, TypeError), (np.array(np.inf), ValueError),
                                        (np.array([1e-6]), TypeError), (np.array(1e-6 + 0j), TypeError),
                                        ("1e-6", TypeError), (-1.0, ValueError)])
def test_invalid_tolerances_are_rejected(tol, error):
    A, b = _identity()
    with pytest.raises(error, match="tol"):
        sc.cg(A, A.codomain.element(b), tol=tol)
    with pytest.raises(error, match="tol"):
        sc.power_iteration(A, x0=b, tol=tol)


def test_valid_array_tolerance_is_accepted():
    A, b = _identity()
    assert sc.cg(A, A.codomain.element(b), tol=np.array(1e-8)).converged


@pytest.mark.regression("cg-preconditioner-type")
def test_cg_names_an_invalid_preconditioner():
    A, b = _identity()
    with pytest.raises(TypeError, match="preconditioner"):
        sc.cg(A, A.codomain.element(b), preconditioner=4)


@pytest.mark.regression("numpy-complex-sign-zero")
def test_complex_sign_at_zero_under_strict_errors():
    ctx = sc.Context(sc.NumpyOps(), np.complex128)
    X = sc.DenseCoordinateSpace((2,), ctx)
    z = ctx.asarray([0j, 1 + 2j])
    expected = np.array([0, (1 + 2j) / np.sqrt(5)])
    with np.errstate(all="raise"):
        np.testing.assert_allclose(X.ops.sign(z), expected)
        np.testing.assert_allclose(sc.L1NormFunctional(X).grad(z), expected)
        sc.LpNormFunctional(X, 2).grad(z)
