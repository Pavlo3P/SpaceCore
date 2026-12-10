"""Elements: checked once at the seam, arithmetic closed in the space, representation per subclass."""
import numpy as np
import pytest

import spacecore as sc
from tests.generators._protocol import GeneratedCase

rng = np.random.default_rng(0)


def herm(n=3):
    a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    return (a + a.conj().T) / 2


def factors(r):
    return rng.standard_normal((3, r)) + 1j * rng.standard_normal((3, r)), rng.standard_normal(r)


@pytest.fixture
def H():
    return sc.HermitianSpace(3, ctx=sc.Context(sc.NumpyOps(), dtype=np.complex128))


def test_dense_arithmetic_matches_numpy(H):
    a, b = herm(), herm()
    x, y = sc.DenseElement(H, a), sc.DenseElement(H, b)
    assert isinstance(x - 2.0 * y, sc.DenseElement)
    np.testing.assert_allclose((x - 2.0 * y).array, a - 2.0 * b)
    np.testing.assert_allclose((-x).array, -a)
    np.testing.assert_allclose(sum([x, y]).array, a + b)


def test_low_rank_stays_factored(H):
    p, q = sc.LowRankElement(H, *factors(1)), sc.LowRankElement(H, *factors(2))
    s = p + q
    assert isinstance(s, sc.LowRankElement) and s.U.shape == (3, 3)
    np.testing.assert_allclose(s.densify(), p.densify() + q.densify())
    assert isinstance(3.0 * s, sc.LowRankElement)
    np.testing.assert_allclose((3.0 * s).densify(), 3.0 * s.densify())


def test_mixed_representations_fall_back_to_dense(H):
    a, p = herm(), sc.LowRankElement(H, *factors(2))
    for s in (sc.DenseElement(H, a) + p, p + sc.DenseElement(H, a)):
        assert isinstance(s, sc.DenseElement)
        np.testing.assert_allclose(s.array, a + p.densify())


def test_scalar_field_guard_and_numpy_scalars(H):
    assert isinstance(np.float64(2.0) * sc.DenseElement(H, herm()), sc.DenseElement)
    for x in (sc.DenseElement(H, herm()), sc.LowRankElement(H, *factors(2))):
        with pytest.raises(sc.SpaceValidationError):
            1j * x


def test_unsupported_operations_raise(H):
    x = sc.DenseElement(H, herm())
    for undefined in (lambda: x * x, lambda: x + herm(), lambda: x @ x):
        with pytest.raises(TypeError):
            undefined()
    real = sc.HermitianSpace(3, ctx=sc.Context(sc.NumpyOps(), dtype=np.float64))
    with pytest.raises(sc.SpaceValidationError):
        x + sc.DenseElement(real, np.eye(3))  # a different space


def test_membership_checked_at_construction(H):
    with pytest.raises(sc.SpaceValidationError):
        sc.DenseElement(H, rng.standard_normal((3, 3)) + 1j)  # not Hermitian
    with pytest.raises(sc.SpaceValidationError):
        sc.LowRankElement(H, np.ones((3, 1), complex), np.array([1j]))  # complex weights
    with pytest.raises(sc.SpaceValidationError):
        sc.LowRankElement(sc.DenseCoordinateSpace((3, 3), H.ctx), *factors(1))


def test_context_is_the_space_context(H):
    x = sc.LowRankElement(H, *factors(2))
    assert x.ctx == H.ctx and x.check_level == H.check_level
    y = x.convert(sc.Context(sc.NumpyOps(), dtype=np.complex64))
    assert y.U.dtype == np.complex64 and y.d.dtype == np.float32  # real weights stay real
    assert y.space.dtype == np.complex64


def test_operator_application(H):
    A = sc.DenseLinOp(H.ctx.asarray(2.0 * np.eye(9).reshape(3, 3, 3, 3)), H, H, H.ctx)
    p = sc.LowRankElement(H, *factors(2))
    y = A @ p
    assert isinstance(y, sc.DenseElement) and y.space == H
    np.testing.assert_allclose(y.array, 2.0 * p.densify())


def test_jit_sees_through_elements():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    # DenseCoordinateSpace: its checks are structural, so they are trace-safe.
    S = sc.DenseCoordinateSpace((3, 3), ctx=sc.Context(sc.JaxOps(), dtype=jnp.float32))
    a = jnp.asarray(rng.standard_normal((3, 3)), dtype=jnp.float32)
    y = jax.jit(lambda u, v: (u + v) * 2.0)(sc.DenseElement(S, a), sc.DenseElement(S, a))
    assert isinstance(y, sc.DenseElement)
    np.testing.assert_allclose(np.asarray(y.array), 4.0 * np.asarray(a), rtol=1e-6)


@pytest.mark.parametrize("shape", [(3,), (2, 3, 1)])
@pytest.mark.regression("lowrank-validation")
def test_low_rank_requires_one_matrix(H, shape):
    with pytest.raises(sc.SpaceValidationError, match="Factors"):
        sc.LowRankElement(H, np.ones(shape), np.ones(1))


@pytest.mark.regression("lowrank-validation")
def test_low_rank_respects_real_storage():
    R = sc.HermitianSpace(2, ctx=sc.Context(sc.NumpyOps(), np.float64))
    with pytest.raises(sc.SpaceValidationError):
        sc.LowRankElement(R, np.array([[1.], [1j]]), np.ones(1))


@pytest.mark.regression("element-domain-geometry")
def test_operator_rejects_element_from_different_geometry():
    ctx = sc.Context(sc.NumpyOps(), np.float64)
    X = sc.DenseCoordinateSpace((2,), ctx)
    Y = sc.DenseCoordinateSpace((2,), ctx, geometry=sc.WeightedInnerProduct(ctx.asarray([1., 2.])))
    with pytest.raises(sc.SpaceValidationError, match="domain"):
        sc.IdentityLinOp(X) @ sc.DenseElement(Y, Y.zeros())


@pytest.mark.regression("lowrank-real-scalar")
@pytest.mark.covers("LowRankElement.__rmul__")
def test_lowrank_scaling_by_complex_typed_real_scalar_keeps_real_weights():
    """Regression `lowrank-real-scalar`: (2+0j) * x must stay a valid low-rank element."""
    import numpy as np
    import spacecore as sc

    ctx = sc.Context(sc.NumpyOps(), np.complex128)
    H = sc.HermitianSpace(2, ctx=ctx)
    x = sc.LowRankElement(H, ctx.asarray([[1], [0]]), np.ones(1))
    y = (2 + 0j) * x
    assert not np.iscomplexobj(y.d)
    sc.LowRankElement(H, y.U, y.d)  # reconstructs: the factors are still valid
    np.testing.assert_allclose(y.densify(), 2 * x.densify())


def test_lowrank_unchecked_complex_scaling_is_not_coerced():
    """At check_level='none' an inadmissible (1+2j) is not silently turned into a real weight."""
    import numpy as np
    import spacecore as sc

    ctx = sc.Context(sc.NumpyOps(), np.complex128)
    H = sc.HermitianSpace(2, ctx=ctx, check_level="none")
    x = sc.LowRankElement(H, ctx.asarray([[1], [0]]), np.ones(1))
    assert ((1 + 2j) * x).d[0] == 1 + 2j


def test_lowrank_traced_complex_scaling_is_not_coerced():
    """Under jax.jit the scalar is not provably real, so its imaginary part is kept."""
    jax = pytest.importorskip("jax")
    import numpy as np
    import spacecore as sc

    cdtype = np.complex128 if jax.config.read("jax_enable_x64") else np.complex64
    ctx = sc.Context(sc.JaxOps(), cdtype)
    H = sc.HermitianSpace(2, ctx=ctx)
    x = sc.LowRankElement(H, ctx.asarray([[1], [0]]), jax.numpy.asarray([1.0]))
    d = jax.jit(lambda s: (s * x).d)(jax.numpy.asarray(1 + 2j))
    assert complex(d[0]) == 1 + 2j


@pytest.mark.regression("lowrank-validation")
@pytest.mark.covers("LowRankElement")
@pytest.mark.parametrize("foreign_factor", ["U", "d"])
def test_low_rank_rejects_a_factor_from_another_backend(H, foreign_factor):
    torch = pytest.importorskip("torch")
    U, d = np.ones((H.n, 1), dtype=complex), np.ones(1)
    if foreign_factor == "U":
        U = torch.as_tensor(U)
    else:
        d = torch.as_tensor(d)
    with pytest.raises(sc.SpaceValidationError, match="dense"):
        sc.LowRankElement(H, U, d)


def _representation_cases():
    ctx = sc.Context(sc.NumpyOps(), np.complex128)
    space = sc.HermitianSpace(2, ctx=ctx)
    U = ctx.asarray([[1., 1j], [1j, 2.]])
    d = np.array([1.5, -.5])
    matrix = (U * d) @ U.conj().T
    return [
        GeneratedCase(sc.DenseElement(space, matrix.copy()), {"matrix": matrix}, id="dense"),
        GeneratedCase(sc.LowRankElement(space, U, d), {"matrix": matrix}, id="signed-factors"),
    ]


@pytest.mark.parametrize("case", _representation_cases(), ids=lambda case: case.id)
@pytest.mark.covers("Element", "Element.densify", "Element.convert", "Element.same_math",
                   "Element.ctx", "Element.dtype", "Element.ops", "Element.check_level",
                   "Element.tree_flatten", "Element.tree_unflatten",
                   "Algebraic.__add__", "Algebraic.__radd__", "Algebraic.__sub__", "Algebraic.__rsub__",
                   "Algebraic.__mul__", "Algebraic.__rmul__", "Algebraic.__neg__",
                   "Algebraic.__matmul__", "Algebraic.__rmatmul__")
def test_stored_representation_obeys_member_and_algebra_contracts(case):
    x, matrix = case.obj, case.reference["matrix"]
    assert x.ctx == x.space.ctx and x.ops.family == "numpy"
    assert x.dtype == np.complex128 and x.check_level == "standard"
    children, aux = x.tree_flatten()
    rebuilt = type(x).tree_unflatten(aux, children)
    assert type(rebuilt) is type(x) and x.same_math(rebuilt)
    np.testing.assert_allclose(rebuilt.densify(), matrix)
    converted = x.convert(sc.Context(sc.NumpyOps(), np.complex64))
    assert converted.dtype == np.complex64 and not x.same_math(converted)
    np.testing.assert_allclose(converted.densify(), matrix, rtol=1e-6)
    assert 0 + x is x
    for result, expected in ((x + x, 2 * matrix), (x - x, np.zeros_like(matrix)),
                             (0 - x, -matrix), (-x, -matrix), (.5 * x, .5 * matrix),
                             (x * 3, 3 * matrix), (x.__rmatmul__(sc.IdentityLinOp(x.space)), matrix)):
        np.testing.assert_allclose(result.densify(), expected, atol=1e-12)
    with pytest.raises(TypeError):
        _ = x @ object()
