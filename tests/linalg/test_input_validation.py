"""Every linalg entry point rejects cheap-to-check improper parameters and data."""
import numpy as np
import pytest

import spacecore as sc

ctx = sc.Context(sc.NumpyOps(), np.float64)
X = sc.DenseCoordinateSpace((3,), ctx)
A = 2.0 * sc.IdentityLinOp(X)
b = ctx.asarray([1.0, 2.0, 3.0])
SOLVERS = {
    "cg": lambda **k: sc.cg(A, X.element(k.pop("v", b)), **k),
    "lsqr": lambda **k: sc.lsqr(A, X.element(k.pop("v", b)), **k),
    "lanczos_smallest": lambda **k: sc.lanczos_smallest(A, k.pop("v", b), **k),
    "power_iteration": lambda **k: sc.power_iteration(A, x0=k.pop("v", b), **k),
    "expm_multiply": lambda **k: sc.expm_multiply(A, k.pop("v", b), **k),
}


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("tol", [-1e-3, float("nan"), float("inf")])
def test_rejects_invalid_tolerance(solver, tol):
    with pytest.raises(ValueError, match="tol must be finite and nonnegative"):
        SOLVERS[solver](tol=tol)


@pytest.mark.parametrize("solver", SOLVERS)
def test_rejects_non_finite_data_when_checked(solver):
    with pytest.raises(ValueError, match="NaN or infinite"):
        SOLVERS[solver](v=ctx.asarray([np.nan, 1.0, 1.0]))


@pytest.mark.parametrize("solver", SOLVERS)
def test_non_finite_data_is_the_callers_responsibility_unchecked(solver):
    Xn = sc.DenseCoordinateSpace((3,), ctx, check_level="none")
    An = 2.0 * sc.IdentityLinOp(Xn)
    v = ctx.asarray([np.nan, 1.0, 1.0])
    call = {"cg": lambda: sc.cg(An, Xn.element(v)), "lsqr": lambda: sc.lsqr(An, Xn.element(v)),
            "lanczos_smallest": lambda: sc.lanczos_smallest(An, v),
            "power_iteration": lambda: sc.power_iteration(An, x0=v),
            "expm_multiply": lambda: sc.expm_multiply(An, v)}[solver]
    call()  # no check, no raise: documented as the caller's responsibility


@pytest.mark.parametrize("name", ["maxiter", "check_every"])
def test_rejects_non_integer_counts(name):
    with pytest.raises(TypeError):
        sc.cg(A, X.element(b), **{name: 2.5})
