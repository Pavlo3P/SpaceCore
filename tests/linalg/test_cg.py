"""Tests for :func:`spacecore.cg` — conjugate gradients.

Checklist section 8, ``cg``:

* Solves SPD systems and matches a direct ``solve`` (dense / diagonal /
  matrix-free, real and complex Hermitian).
* Convergence diagnostics (``converged`` / ``num_iters`` / ``residual_norm``)
  are correct and observable; tolerance is respected.
* ``x0`` default is the zero vector and an explicit ``x0`` is honored.
* Geometry awareness: weighted inner products give the metric solution and
  metric residual norm.
* JAX ``jit`` round-trip preserves correctness.
* Rectangular operators and (under checks) batched right-hand sides are
  rejected; strict checks reject non-Hermitian operators.
"""
from __future__ import annotations

import numpy as np
import pytest

import spacecore as sc

from tests._helpers import has_jax, jax_real_dtype, to_numpy
from tests.linalg._helpers import backend_params, make_ctx


def _metric_spd_matrix(ctx):
    """SPD-in-metric operator matrix for the weighted-space tests."""
    weights = np.asarray([2.0, 5.0, 11.0])
    symmetric_spd = np.asarray(
        [[6.0, 1.0, 0.5], [1.0, 5.0, -0.25], [0.5, -0.25, 4.0]]
    )
    return ctx.asarray(symmetric_spd / weights[:, None])


def _weighted_space(ctx):
    return sc.DenseCoordinateSpace(
        (3,), ctx, geometry=sc.WeightedInnerProduct(ctx.asarray([2.0, 5.0, 11.0]))
    )


# ===========================================================================
# SPD solves across backends
# ===========================================================================
class TestSPDSolves:
    @pytest.mark.parametrize("backend_name,dtype", backend_params())
    def test_solves_small_spd_system(self, backend_name, dtype):
        ctx = make_ctx(backend_name, dtype)
        space = sc.DenseCoordinateSpace((2,), ctx)
        A = sc.DenseLinOp(ctx.asarray([[4.0, 1.0], [1.0, 3.0]]), space, space, ctx)
        b = ctx.asarray([1.0, 2.0])

        result = sc.cg(A, space.element(b), tol=1e-7, maxiter=10)

        assert result.x.space == A.domain
        np.testing.assert_allclose(
            to_numpy(result.x.value),
            np.linalg.solve([[4.0, 1.0], [1.0, 3.0]], [1.0, 2.0]),
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(to_numpy(A.A @ result.x.value), to_numpy(b), rtol=1e-5, atol=1e-5)
        assert bool(to_numpy(result.converged))

    def test_solves_complex_hermitian_positive_definite(self):
        ctx = make_ctx(dtype=np.complex128)
        space = sc.DenseCoordinateSpace((2,), ctx)
        matrix = np.array([[4.0, 1.0 + 1.0j], [1.0 - 1.0j, 3.0]], dtype=np.complex128)
        A = sc.DenseLinOp(ctx.asarray(matrix), space, space, ctx)
        b = ctx.asarray([1.0 + 2.0j, 3.0 - 1.0j])

        result = sc.cg(A, space.element(b), tol=1e-10, maxiter=10)

        np.testing.assert_allclose(to_numpy(result.x.value), np.linalg.solve(matrix, to_numpy(b)), rtol=1e-8)
        assert bool(to_numpy(result.converged))

    @pytest.mark.parametrize("operator_kind", ["dense", "diagonal", "matrix-free"])
    def test_reference_cases_match_direct_solve(self, operator_kind):
        ctx = make_ctx(check_level="standard")
        space = sc.DenseCoordinateSpace((3,), ctx)
        matrix = np.asarray([[6.0, 1.0, 0.5], [1.0, 5.0, -0.25], [0.5, -0.25, 4.0]])
        if operator_kind == "diagonal":
            matrix = np.diag([2.0, 5.0, 11.0])
            operator = sc.DiagonalLinOp(ctx.asarray(np.diag(matrix)), space, ctx)
        elif operator_kind == "matrix-free":
            backend = ctx.asarray(matrix)
            operator = sc.MatrixFreeLinOp(
                lambda x: backend @ x, lambda y: backend.T @ y, space, space, ctx
            )
        else:
            operator = sc.DenseLinOp(ctx.asarray(matrix), space, space, ctx)
        b = ctx.asarray([1.0, -2.0, 3.0])

        result = sc.cg(operator, space.element(b), tol=1e-12, maxiter=8, check_every=1)
        expected = np.linalg.solve(matrix, to_numpy(b))

        np.testing.assert_allclose(to_numpy(result.x.value), expected, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(to_numpy(matrix @ result.x.value - b), 0.0, atol=1e-10)
        assert bool(to_numpy(result.converged))
        assert 0 < int(to_numpy(result.num_iters)) <= 3


# ===========================================================================
# Convergence diagnostics & tolerance
# ===========================================================================
class TestDiagnostics:
    def test_tolerance_and_iteration_status_observable(self):
        ctx = make_ctx()
        space = sc.DenseCoordinateSpace((2,), ctx)
        operator = sc.DiagonalLinOp(ctx.asarray([2.0, 5.0]), space, ctx)
        b = space.element(ctx.asarray([1.0, 1.0]))

        stopped = sc.cg(operator, b, tol=0.0, atol=0.0, maxiter=0)
        converged = sc.cg(operator, b, tol=1e-12, maxiter=2, check_every=1)

        assert not bool(to_numpy(stopped.converged))
        assert int(to_numpy(stopped.num_iters)) == 0
        assert bool(to_numpy(converged.converged))
        assert int(to_numpy(converged.num_iters)) <= 2

    def test_float64_spd_residual_below_1e_minus_10(self):
        ctx = make_ctx(dtype=np.float64)
        space = sc.DenseCoordinateSpace((4,), ctx)
        matrix = np.array(
            [[6.0, 1.0, 0.5, 0.0], [1.0, 5.0, 0.0, 0.25],
             [0.5, 0.0, 4.0, 0.75], [0.0, 0.25, 0.75, 3.0]],
            dtype=np.float64,
        )
        A = sc.DenseLinOp(ctx.asarray(matrix), space, space, ctx)
        b = ctx.asarray([1.0, -2.0, 0.5, 3.0])

        result = sc.cg(A, space.element(b), tol=1e-13, maxiter=20, check_every=1)

        assert bool(to_numpy(result.converged))
        assert np.linalg.norm(A.A @ result.x.value - b) < 1e-10

    def test_regression_removes_sqrt_epsilon_residual_floor(self):
        ctx = make_ctx(dtype=np.float64)
        space = sc.DenseCoordinateSpace((2,), ctx)
        A = sc.DiagonalLinOp(ctx.asarray([1.0, 1.0e4]), space, ctx)
        b = ctx.asarray([1.0, 1.0e-12])

        result = sc.cg(A, space.element(b), tol=1e-13, maxiter=4, check_every=1)

        assert bool(to_numpy(result.converged))
        assert np.linalg.norm(A.A @ result.x.value - b) < 1e-10

    @pytest.mark.parametrize("operator_scale,rhs_scale,preconditioner_scale", [
        (1., 1e-20, 1.), (1e-20, 1., 1.), (1., 1., 1e-20),
        (1., 1e-155, 1.),
    ])
    @pytest.mark.regression("cg-scaling")
    def test_scaled_identity(self, operator_scale, rhs_scale, preconditioner_scale):
        ctx = make_ctx()
        X = sc.DenseCoordinateSpace((1,), ctx)
        identity = sc.IdentityLinOp(X)
        b = ctx.asarray([rhs_scale])
        result = sc.cg(operator_scale * identity, X.element(b),
                       preconditioner=preconditioner_scale * identity, maxiter=2)
        assert bool(result.converged)
        np.testing.assert_allclose(result.x.value, b / operator_scale, atol=0.)

    def test_final_iteration_refreshes_residual_with_sparse_checks(self):
        ctx = make_ctx(dtype=np.float64)
        space = sc.DenseCoordinateSpace((2,), ctx)
        A = sc.DenseLinOp(ctx.asarray([[4.0, 1.0], [1.0, 3.0]]), space, space, ctx)
        b = ctx.asarray([1.0, 2.0])

        result = sc.cg(A, space.element(b), tol=1e-12, maxiter=2, check_every=10)

        actual_residual = np.linalg.norm(A.A @ result.x.value - b)
        assert bool(to_numpy(result.converged))
        np.testing.assert_allclose(to_numpy(result.residual_norm), to_numpy(actual_residual), atol=1e-14)


# ===========================================================================
# x0 handling
# ===========================================================================
class TestInitialGuess:
    def test_default_x0_is_zero_vector(self):
        ctx = make_ctx()
        space = sc.DenseCoordinateSpace((2,), ctx)
        A = sc.DenseLinOp(ctx.asarray([[4.0, 1.0], [1.0, 3.0]]), space, space, ctx)
        b = ctx.asarray([1.0, 2.0])
        # No x0 supplied -> defaults to zeros and still converges.
        result = sc.cg(A, space.element(b), tol=1e-12, maxiter=10, check_every=1)
        assert bool(to_numpy(result.converged))

    def test_exact_x0_converges_immediately(self):
        ctx = make_ctx()
        space = sc.DenseCoordinateSpace((2,), ctx)
        A = sc.DiagonalLinOp(ctx.asarray([2.0, 5.0]), space, ctx)
        b = space.element(ctx.asarray([2.0, 5.0]))
        x_star = space.element(ctx.asarray([1.0, 1.0]))

        result = sc.cg(A, b, x0=x_star, tol=1e-12, maxiter=5, check_every=1)

        assert bool(to_numpy(result.converged))
        assert int(to_numpy(result.num_iters)) == 0


# ===========================================================================
# Geometry awareness (weighted inner products)
# ===========================================================================
class TestWeightedGeometry:
    def test_uses_weighted_inner_products_and_residual_norms(self):
        ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
        space = _weighted_space(ctx)
        A = sc.DenseLinOp(_metric_spd_matrix(ctx), space, space, ctx)
        x_true = ctx.asarray([1.0, -2.0, 0.5])
        b = A.A @ x_true

        result = sc.cg(A, space.element(b), tol=1e-12, maxiter=8, check_every=2)
        residual = A.A @ result.x.value - b

        np.testing.assert_allclose(to_numpy(result.x.value), to_numpy(x_true), rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(to_numpy(result.residual_norm), space._norm_core(residual), atol=1e-12)
        assert bool(result.converged)


# ===========================================================================
# Rejections
# ===========================================================================
class TestRejections:
    @pytest.mark.parametrize("argument", ["b", "x0"])
    def test_requires_an_element_of_the_right_space(self, argument):
        ctx = make_ctx(check_level="standard")
        space = sc.DenseCoordinateSpace((3,), ctx)
        A = sc.IdentityLinOp(space)
        data = ctx.asarray([1.0, 2.0, 3.0])
        inputs = {"b": space.element(data)}
        # A foreign metric can have the same shape and dtype.
        for invalid in (data, _weighted_space(ctx).element(data)):
            inputs[argument] = invalid
            with pytest.raises(sc.SpaceValidationError):
                sc.cg(A, **inputs)
        inputs[argument] = space.element(data * np.nan)
        with pytest.raises(ValueError, match="NaN or infinite"):
            sc.cg(A, **inputs)

    def test_rejects_rectangular_operator(self):
        ctx = make_ctx()
        domain = sc.DenseCoordinateSpace((2,), ctx)
        codomain = sc.DenseCoordinateSpace((3,), ctx)
        A = sc.DenseLinOp(ctx.asarray([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]), domain, codomain, ctx)
        with pytest.raises(ValueError, match="square LinOp"):
            sc.cg(A, codomain.element(ctx.asarray([1.0, 2.0, 3.0])))

    def test_strict_checks_reject_non_hermitian(self):
        ctx = make_ctx(check_level="strict")
        space = sc.DenseCoordinateSpace((2,), ctx)
        A = sc.DenseLinOp(ctx.asarray([[1.0, 2.0], [0.0, 3.0]]), space, space, ctx)
        with pytest.raises(ValueError, match="Hermitian"):
            sc.cg(A, space.element(ctx.asarray([1.0, 2.0])))

    def test_rejects_provably_non_hermitian_on_weighted_space(self):
        """A symmetric matrix on a weighted space is provably non-self-adjoint.

        ``is_hermitian()`` is ``False`` here, so cg must reject it at entry even
        at the default (non-strict) check level.
        """
        ctx = make_ctx(check_level="standard")  # default check level, not strict
        space = _weighted_space(ctx)
        A = sc.DenseLinOp(_metric_spd_matrix(ctx), space, space, ctx)
        # The metric SPD matrix used elsewhere is asymmetric; use a plainly
        # symmetric matrix so that the only reason cg rejects it is the
        # weighted geometry making it non-self-adjoint.
        symmetric = ctx.asarray([[6.0, 1.0, 0.5], [1.0, 5.0, -0.25], [0.5, -0.25, 4.0]])
        A = sc.DenseLinOp(symmetric, space, space, ctx)
        assert A.is_hermitian() is False
        with pytest.raises(ValueError, match="Hermitian"):
            sc.cg(A, space.element(ctx.asarray([1.0, 2.0, 3.0])))

    def test_normal_operator_on_weighted_space_runs_and_converges(self):
        """B = A.H @ A + lam * Identity is provably Hermitian and cg solves it."""
        ctx = make_ctx()
        space = _weighted_space(ctx)
        symmetric = ctx.asarray([[6.0, 1.0, 0.5], [1.0, 5.0, -0.25], [0.5, -0.25, 4.0]])
        A = sc.DenseLinOp(symmetric, space, space, ctx)
        B = A.H @ A + 0.5 * sc.IdentityLinOp(space, ctx)
        assert B.is_hermitian() is True
        b = ctx.asarray([1.0, 2.0, 3.0])
        result = sc.cg(B, space.element(b), tol=1e-12, maxiter=50)
        assert bool(result.converged)
        residual = B._apply_core(result.x.value) - b
        np.testing.assert_allclose(space._norm_core(residual), 0.0, atol=1e-8)

    def test_accepts_matrix_free_with_unknown_hermiticity(self):
        """A matrix-free operator has is_hermitian() == None and is not rejected."""
        ctx = make_ctx()
        space = sc.DenseCoordinateSpace((3,), ctx)
        matrix = ctx.asarray([[6.0, 1.0, 0.5], [1.0, 5.0, -0.25], [0.5, -0.25, 4.0]])
        A = sc.MatrixFreeLinOp(lambda x: matrix @ x, lambda y: matrix.T @ y, space, space, ctx)
        assert A.is_hermitian() is None
        b = ctx.asarray([1.0, 2.0, 3.0])
        result = sc.cg(A, space.element(b), tol=1e-12, maxiter=50)
        assert bool(result.converged)


# ===========================================================================
# JAX jit
# ===========================================================================
@pytest.mark.skipif(not has_jax(), reason="jax is not installed")
def test_cg_jit_compiles_with_operator_argument():
    import jax

    ctx = make_ctx("jax", jax_real_dtype())
    space = sc.DenseCoordinateSpace((2,), ctx)
    op = sc.DenseLinOp(ctx.asarray([[4.0, 1.0], [1.0, 3.0]]), space, space, ctx)

    solve = jax.jit(lambda A, b: sc.cg(A, b, maxiter=10).x)
    x = solve(op, space.element(ctx.asarray([1.0, 2.0])))
    assert x.space == space

    np.testing.assert_allclose(to_numpy(x.value), [0.09090909, 0.63636364], rtol=1e-5, atol=1e-5)


@pytest.mark.regression("cg-residual-underflow")
@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_cg_solves_identity_at_extreme_scale(scale):
    """Squared norms of a representable right-hand side must not underflow or overflow."""
    ctx = sc.Context(sc.NumpyOps(), np.float64)
    X = sc.DenseCoordinateSpace((2,), ctx)
    b = ctx.asarray([scale, -0.5 * scale])
    r = sc.cg(sc.IdentityLinOp(X), X.element(b), maxiter=2)
    assert bool(r.converged)
    np.testing.assert_allclose(r.x.value, b, rtol=1e-12)
    assert r.residual_norm <= 1e-6 * np.linalg.norm(np.asarray(b) / scale) * scale


def test_cg_absolute_tolerance_is_in_original_units():
    """atol is compared with the residual of the original system, not the rescaled one."""
    ctx = sc.Context(sc.NumpyOps(), np.float64)
    X = sc.DenseCoordinateSpace((1,), ctx)
    A = sc.DenseLinOp(ctx.asarray([[2.0]]), X, X, ctx)
    r = sc.cg(A, X.element(ctx.asarray([1e3])), tol=0.0, atol=1e-9, maxiter=0)
    assert not bool(r.converged)
    np.testing.assert_allclose(r.residual_norm, 1e3)


@pytest.mark.regression("cg-residual-underflow")
def test_cg_subnormal_right_hand_side_stays_finite():
    ctx = sc.Context(sc.NumpyOps(), np.float64)
    X = sc.DenseCoordinateSpace((1,), ctx)
    b = X.element(ctx.asarray([1e-320]))
    r = sc.cg(sc.IdentityLinOp(X), b, x0=X.element(ctx.asarray([0.0])), maxiter=2)
    assert bool(r.converged) and np.isfinite(r.x.value).all()
    np.testing.assert_allclose(r.x.value, [1e-320], rtol=1e-3)  # subnormal: few significant bits


@pytest.mark.regression("cg-residual-underflow")
def test_cg_scale_accounts_for_the_initial_residual():
    """b = 0 with a tiny nonzero x0: the initial residual is not zero, so x0 is not a solution."""
    ctx = sc.Context(sc.NumpyOps(), np.float64)
    X = sc.DenseCoordinateSpace((1,), ctx)
    b, x0 = X.element(ctx.asarray([0.0])), X.element(ctx.asarray([1e-200]))
    r = sc.cg(sc.IdentityLinOp(X), b, x0=x0, maxiter=0)
    assert not bool(r.converged)
    np.testing.assert_allclose(r.residual_norm, 1e-200)
    r = sc.cg(sc.IdentityLinOp(X), b, x0=x0, maxiter=2)
    assert bool(r.converged) and r.x.value[0] == 0.0


@pytest.mark.regression("cg-residual-underflow")
def test_exact_warm_start_with_subnormal_rhs_is_returned_unchanged():
    ctx = make_ctx("numpy", np.float64)
    X = sc.DenseCoordinateSpace((1,), ctx)
    A = sc.DiagonalLinOp(ctx.asarray([1e-310]), X)
    x0 = ctx.asarray([10.])
    result = sc.cg(A, X.element(A.A @ x0), x0=X.element(x0), maxiter=0, tol=0., atol=0.)
    np.testing.assert_array_equal(result.x.value, x0)
    assert bool(result.converged) and result.residual_norm == 0


@pytest.mark.regression("cg-residual-underflow")
def test_small_warm_start_residual_is_measured_independently_of_rhs():
    ctx = make_ctx("numpy", np.float64)
    X = sc.DenseCoordinateSpace((2,), ctx)
    x0, b = ctx.asarray([1., 0.]), ctx.asarray([1., 1e-200])
    result = sc.cg(sc.IdentityLinOp(X), X.element(b), x0=X.element(x0), maxiter=0, tol=0., atol=0.)
    np.testing.assert_array_equal(result.x.value, x0)
    assert not bool(result.converged)
    np.testing.assert_allclose(result.residual_norm / 1e-200, 1.)


@pytest.mark.regression("cg-residual-underflow")
def test_relative_stopping_does_not_restore_unrepresentable_rhs_norm():
    ctx = make_ctx("numpy", np.float64)
    X = sc.DenseCoordinateSpace((4,), ctx)
    b = ctx.asarray(np.full(4, np.ldexp(1., 1023)))
    with np.errstate(over="ignore"):
        result = sc.cg(sc.IdentityLinOp(X), X.element(b), maxiter=2, check_every=1, tol=1e-8)
    np.testing.assert_array_equal(result.x.value, b)
    assert bool(result.converged) and result.num_iters == 1


@pytest.mark.regression("cg-residual-underflow")
@pytest.mark.parametrize("offset, expected_iters", [(0.0, 0), (1e-200, 1)])
def test_zero_tolerance_with_overflowing_scale_ratio_is_not_nan(offset, expected_iters):
    # ||b|| / max|r0| = 1e400 overflows; tol = 0 must still give a zero threshold, not 0 * inf.
    ctx = sc.Context(sc.NumpyOps(), np.float64)
    X = sc.DenseCoordinateSpace((2,), ctx, check_level="none")
    with np.errstate(all="ignore"):
        b = X.element(ctx.asarray([1e200, offset]))
        x0 = X.element(ctx.asarray([1e200, 0.0]))
        r = sc.cg(sc.IdentityLinOp(X), b, x0=x0,
                  tol=0.0, atol=0.0, maxiter=2, check_every=1)
    assert bool(r.converged) and int(r.num_iters) == expected_iters
    assert r.x.value[1] == offset and float(r.residual_norm) == 0.0


def test_cg_with_signed_hermitian_factors(numpy_complex_ctx):
    H = sc.HermitianSpace(2, ctx=numpy_complex_ctx)
    U = numpy_complex_ctx.asarray([[1, 1j], [0, 2]])
    d = np.array([3., -1.])
    b = H.element((U, d))
    result = sc.cg(sc.IdentityLinOp(H), b)
    assert result.x.space == H
    np.testing.assert_allclose(result.x.value, (U * d) @ U.conj().T)
    # Entering the solver must leave the right hand side in factored form.
    assert b.value[0] is U and b.value[1] is d


def test_cg_checks_factor_weights_before_iteration(numpy_complex_ctx):
    H = sc.HermitianSpace(2, ctx=numpy_complex_ctx)
    b = H.element((numpy_complex_ctx.asarray([[1], [1j]]), np.array([np.nan])))
    with pytest.raises(ValueError, match="NaN or infinite"):
        sc.cg(sc.IdentityLinOp(H), b)
