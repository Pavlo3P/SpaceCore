"""A space with no coordinates, only its own geometry, is enough for operators,
solvers and elements; nothing densifies behind the user's back."""
import warnings

import numpy as np
import pytest

import spacecore as sc
from tests.linalg.test_native_krylov import Pair, PairSpace, as_numpy


def _setup(space_type=PairSpace):
    ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
    X = space_type(ctx)
    diag = np.array([3.0, 2.0, 5.0])  # self-adjoint for inner = 2 x0 y0 + x1.y1

    def apply(x):
        return Pair(diag[0] * x.head, diag[1:] * x.tail)

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a native space must not trigger the coordinate-adjoint warning
        A = sc.MatrixFreeLinOp(apply, apply, X, X, ctx)
    b = Pair(np.asarray(1.0), np.array([2.0, -1.0]))
    return ctx, X, A, b, diag


def test_non_coordinate_space_carries_its_own_geometry():
    ctx, X, A, b, diag = _setup()
    assert X.is_euclidean is False
    rhs = X.element(b)
    np.testing.assert_allclose(as_numpy(X.riesz_inverse(X.riesz(rhs)).value), as_numpy(b))
    x = sc.cg(A, rhs, maxiter=10, tol=1e-12).x
    assert x.space == X
    np.testing.assert_allclose(as_numpy(x.value), as_numpy(b) / diag)


def test_element_checks_factors_without_densifying():
    calls = []

    class Counting(sc.HermitianSpace):
        def _check_member(self, payload):
            calls.append("check")
            super()._check_member(payload)

        def _densify_core(self, payload):
            calls.append("densify")
            return super()._densify_core(payload)

    ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
    factors = np.ones((2, 1)), np.ones(1)
    Counting(2, ctx=ctx, check_level="none").element(factors)
    assert calls == []
    H = Counting(2, ctx=ctx, check_level="standard")
    x = H.element(factors)
    assert calls == ["check"]
    y = sc.IdentityLinOp(H).apply(x)
    assert isinstance(y.value, sc.Factors)
    assert "densify" not in calls
    np.testing.assert_array_equal(H.densify(y).value, np.ones((2, 2)))
    assert calls.count("densify") == 1


def test_element_without_member_form_raises_capability_error():
    token = object()

    class OpaqueSpace(PairSpace):
        """Accept an opaque token but refuse to supply its arithmetic payload."""

        def _check_member(self, payload):
            if payload is not token:
                super()._check_member(payload)

        def _unwrap(self, x, check=None, batched=False):
            payload = super()._unwrap(x, check, batched)
            if payload is token:
                raise sc.CapabilityError("This token has no arithmetic payload.")
            return payload

    _, X, A, b, _ = _setup(OpaqueSpace)
    e = X.element(token)
    with pytest.raises(sc.CapabilityError):
        e + e
    with pytest.raises(sc.CapabilityError):
        2.0 * e
    with pytest.raises(sc.CapabilityError):
        A @ e
    # A native member wrapped as-is uses the space's own arithmetic.
    s = X.element(b) + X.element(b)
    np.testing.assert_allclose(as_numpy(s.value), 2 * as_numpy(b))
