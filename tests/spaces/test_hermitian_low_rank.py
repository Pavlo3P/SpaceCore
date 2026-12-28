"""HermitianSpace takes a factored member through its factors, matching the dense matrix."""
import numpy as np
import pytest

import spacecore as sc


def _setup(ctx, complex_field):
    # Indefinite weights on non-orthogonal columns (ChatGPT's suggestion): no PSD or
    # eigenvector assumption can pass by accident.
    rng = np.random.default_rng(0)
    def mk(r):
        return rng.standard_normal((6, r)) + (1j * rng.standard_normal((6, r)) if complex_field else 0)
    def weights(a):
        return ctx.ops.asarray(np.array(a), dtype=ctx.ops.real_dtype(ctx.dtype))
    H = sc.HermitianSpace(6, ctx=ctx)
    L1 = H.element((ctx.asarray(mk(3)), weights([2.0, -1.5, 0.3])))
    L2 = H.element((ctx.asarray(mk(2)), weights([-0.7, 1.1])))
    B = mk(6)
    return H, L1, L2, H.element(ctx.asarray(B + B.conj().T))


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_factored_operations_match_dense(dtype):
    ctx = sc.Context(sc.NumpyOps(), dtype)
    H, L1, L2, B = _setup(ctx, dtype is np.complex128)
    D1, D2 = np.asarray(H.densify(L1).value), np.asarray(H.densify(L2).value)
    def fro(a, b):
        return np.real(np.vdot(a, b))
    np.testing.assert_allclose(H.inner(L1, L2), fro(D1, D2), rtol=1e-12)
    np.testing.assert_allclose(H.inner(L1, B), fro(D1, B.value), rtol=1e-12)
    np.testing.assert_allclose(H.inner(B, L1), fro(B.value, D1), rtol=1e-12)
    np.testing.assert_allclose(H.norm(L1), np.linalg.norm(D1), rtol=1e-12)
    np.testing.assert_allclose(H.trace(L1), np.real(np.trace(D1)), rtol=1e-12)
    np.testing.assert_allclose(sc.SquaredL2NormFunctional(H).value(L1), np.linalg.norm(D1) ** 2 / 2, rtol=1e-12)


@pytest.mark.parametrize("level", ["none", "standard"])
def test_dense_operations_require_explicit_densification(level):
    ctx = sc.Context(sc.NumpyOps(), np.float64)
    H = sc.HermitianSpace(2, ctx, check_level=level)
    x = H.element((np.array([[1.], [0.]]), np.array([-2.])))
    for operation in (H.spectrum, H.spectral_decompose, H.determinant, H.psd_proj,
                      lambda z: H.spectral_apply(z, np.abs),
                      lambda z: H.jordan(z, H.unit()), lambda z: H.jordan(H.unit(), z)):
        with pytest.raises(sc.CapabilityError, match="densify"):
            operation(x)
    dense = H.densify(x)
    np.testing.assert_array_equal(H.spectrum(dense), [-2., 0.])
    np.testing.assert_array_equal(H.jordan(dense, H.unit()).value, dense.value)
    np.testing.assert_array_equal(H.psd_proj(dense).value, np.zeros((2, 2)))


def test_membership_accepts_own_and_rejects_foreign_space():
    ctx = sc.Context(sc.NumpyOps(), np.float64)
    H, L1, _, _ = _setup(ctx, False)
    H.check_member(L1.payload)
    other = sc.HermitianSpace(5, ctx=ctx)
    with pytest.raises(sc.SpaceValidationError):
        other.check_member(L1.payload)
    with pytest.raises(sc.SpaceValidationError, match="Expected an element"):
        other.norm(L1)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_factored_operations_compile(backend):
    from tests.test_compile import _backend

    ctx, compile_ = _backend(backend)
    H, L1, L2, B = _setup(ctx, False)
    def call(a, b, m):
        return (H.inner(a, b), H.inner(a, m), H.trace(a), H.norm(a))
    for eager, compiled in zip(call(L1, L2, B), compile_(call)(L1, L2, B)):
        np.testing.assert_allclose(np.asarray(compiled), np.asarray(eager), rtol=1e-4)


@pytest.mark.regression("low-rank-signed-norm-cancellation")
@pytest.mark.parametrize("n", [2, 3])  # rank = n takes the dense branch, rank < n the QR one
def test_signed_factor_norm_does_not_cancel_in_float32(n):
    # The second column's squared norm rounds to 1, so the Gram form cancelled to 0.
    ctx = sc.Context(sc.NumpyOps(), np.float32)
    H = sc.HermitianSpace(n, ctx=ctx)
    U = np.zeros((n, 2))
    U[0], U[1, 1] = 1, 1e-4
    L = H.element((ctx.asarray(U), ctx.asarray([1, -1])))
    np.testing.assert_allclose(H.norm(L), H.norm(H.densify(L)), rtol=1e-3)
    np.testing.assert_allclose(sc.SquaredL2NormFunctional(H)(L), 1e-8, rtol=1e-3)  # ||L||^2 / 2 = 2 (1e-4)^2 / 2


@pytest.mark.regression("low-rank-qr-factor-gradient")
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_factor_gradient_with_dependent_columns(backend, compiled):
    # Two identical columns: QR's derivative is NaN; the gradient must match the dense one.
    from tests.test_compile import _backend

    ctx, compile_ = _backend(backend)
    H = sc.HermitianSpace(3, ctx=ctx)
    f = sc.SquaredL2NormFunctional(H)
    d = ctx.asarray([1.0, 2.0])
    U0 = np.array([[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    D = (U0 * [1.0, 2.0]) @ U0.T
    expected = 2 * (D @ U0) * [1.0, 2.0]  # d/dU of ||U diag(d) U^T||^2 / 2
    def loss(U):
        return f(H.element((U, d)))
    if backend == "jax":
        import jax
        grad = jax.grad(loss)
        grad = jax.jit(grad) if compiled else grad
        actual = grad(ctx.asarray(U0))
    else:
        import torch
        def grad(U):
            U = U.detach().requires_grad_()
            return torch.autograd.grad(loss(U), U)[0]
        actual = (torch.compile(grad) if compiled else grad)(ctx.asarray(U0))
    np.testing.assert_allclose(np.asarray(actual), expected, rtol=1e-6)


@pytest.mark.regression("low-rank-signed-norm-cancellation")
@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_forward_value_survives_scaling_and_adjacent_columns(backend):
    # ChatGPT's controls: a rescaled rank-one projector overflowed the unweighted Gram
    # square, and two adjacent columns with weights [1, -1] rounded the value to zero.
    from tests.test_compile import _backend

    ops = _backend(backend)[0].ops if backend != "numpy" else sc.NumpyOps()
    ctx = sc.Context(ops, ops.xp.float32)
    H = sc.HermitianSpace(3, ctx=ctx)
    big = H.element((ctx.asarray([[1e10], [0.0], [0.0]]), ctx.asarray([1e-20])))
    assert abs(float(H.inner(big, big)) - 1.0) < 1e-5
    # Finite value 1e20 whose unweighted Gram entry 1e40 overflows float32: was NaN on JAX/Torch.
    huge = H.element((ctx.asarray([[1e20], [0.0], [0.0]]), ctx.asarray([1e-30])))
    np.testing.assert_allclose(float(H.inner(huge, huge)), 1e20, rtol=1e-5)
    eye = H.element(ctx.asarray(np.eye(3, dtype=np.float32)))  # mixed low-rank/dense pairing and trace: 1e-30 * 1e40
    np.testing.assert_allclose(float(H.inner(huge, eye)), 1e10, rtol=1e-5)
    np.testing.assert_allclose(float(H.trace(huge)), 1e10, rtol=1e-5)
    a = np.float32(0.4452)
    U = np.array([[a, np.nextafter(a, np.float32(np.inf))], [0, 0], [0, 0]], dtype=np.float32)
    near = H.element((ctx.asarray(U), ctx.asarray([1.0, -1.0])))
    assert float(H.inner(near, near)) > 0


def test_factors_must_have_the_dtype_of_the_space():
    """Real factors in a complex space are rejected at construction, not later by densify."""
    H = sc.HermitianSpace(2, sc.Context(sc.NumpyOps(), dtype=np.complex128))
    with pytest.raises(sc.SpaceValidationError, match="Factors need U of dtype complex128"):
        H.element((np.ones((2, 1)), np.ones(1)))
    with pytest.raises(sc.SpaceValidationError, match="real weights"):
        H.element((np.ones((2, 1), dtype=np.complex128), np.ones(1, dtype=np.float32)))
    x = H.element((np.ones((2, 1), dtype=np.complex128), np.ones(1)))
    np.testing.assert_allclose((x + H.zeros()).value, np.ones((2, 2)))
