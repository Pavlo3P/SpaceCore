"""Elements: checked once at the seam, arithmetic closed in the space, representation in the payload."""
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
    x, y = H.element(a), H.element(b)
    assert isinstance(x - 2.0 * y, sc.Element)
    np.testing.assert_allclose((x - 2.0 * y).value, a - 2.0 * b)
    np.testing.assert_allclose((-x).value, -a)
    np.testing.assert_allclose(sum([x, y]).value, a + b)


def test_low_rank_stays_factored(H):
    p, q = H.element(factors(1)), H.element(factors(2))
    s = p + q
    assert isinstance(s.payload, sc.Factors) and s.payload.U.shape == (3, 3)
    np.testing.assert_allclose(H.densify(s).value, H.densify(p).value + H.densify(q).value)
    assert isinstance((3.0 * s).payload, sc.Factors)
    np.testing.assert_allclose(H.densify(3.0 * s).value, 3.0 * H.densify(s).value)


def test_mixed_representations_fall_back_to_dense(H):
    a, p = herm(), H.element(factors(2))
    for s in (H.element(a) + p, p + H.element(a)):
        assert not isinstance(s.payload, sc.Factors)
        np.testing.assert_allclose(s.value, a + H.densify(p).value)


def test_scalar_field_guard_and_numpy_scalars(H):
    assert isinstance(np.float64(2.0) * H.element(herm()), sc.Element)
    for x in (H.element(herm()), H.element(factors(2))):
        with pytest.raises(sc.SpaceValidationError):
            1j * x


def test_unsupported_operations_raise(H):
    x = H.element(herm())
    for undefined in (lambda: x * x, lambda: x + herm(), lambda: x @ x):
        with pytest.raises(TypeError):
            undefined()
    real = sc.HermitianSpace(3, ctx=sc.Context(sc.NumpyOps(), dtype=np.float64))
    with pytest.raises(sc.SpaceValidationError):
        x + real.element(np.eye(3))  # a different space


def test_membership_checked_by_space_element_not_by_the_constructor(H):
    with pytest.raises(sc.SpaceValidationError):
        H.element(rng.standard_normal((3, 3)) + 1j)  # not Hermitian
    with pytest.raises(sc.SpaceValidationError):
        H.element((np.ones((3, 1), complex), np.array([1j])))  # complex weights
    with pytest.raises(sc.SpaceValidationError):
        sc.DenseCoordinateSpace((3, 3), H.ctx).element(factors(1))
    assert sc.Element(H, np.ones((3, 2))).space is H  # the constructor does not check


def test_element_refers_to_its_space_and_gives_its_data_back(H):
    U, d = factors(2)
    x = H.element((U, d))
    assert x.space is H and isinstance(x.value, sc.Factors)
    assert x.payload.U is U and x.payload.d is d
    a = herm()
    assert H.element(a).value is a and H.element(a)[0, 1] == a[0, 1]


def test_operator_application(H):
    A = sc.DenseLinOp(H.ctx.asarray(2.0 * np.eye(9).reshape(3, 3, 3, 3)), H, H, H.ctx)
    p = H.element(factors(2))
    with pytest.raises(sc.CapabilityError, match="densify"):
        A @ p  # nothing densifies implicitly
    y = A @ H.densify(p)
    assert isinstance(y, sc.Element) and y.space == H
    np.testing.assert_allclose(y.value, 2.0 * H.densify(p).value)


def test_jit_sees_through_elements():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    # DenseCoordinateSpace: its checks are structural, so they are trace-safe.
    S = sc.DenseCoordinateSpace((3, 3), ctx=sc.Context(sc.JaxOps(), dtype=jnp.float32))
    a = jnp.asarray(rng.standard_normal((3, 3)), dtype=jnp.float32)
    y = jax.jit(lambda u, v: (u + v) * 2.0)(S.element(a), S.element(a))
    assert isinstance(y, sc.Element) and y.space == S
    np.testing.assert_allclose(np.asarray(y.value), 4.0 * np.asarray(a), rtol=1e-6)


@pytest.mark.parametrize("shape", [(3,), (2, 3, 1)])
@pytest.mark.regression("lowrank-validation")
def test_low_rank_requires_one_matrix(H, shape):
    with pytest.raises(sc.SpaceValidationError, match="Factors"):
        H.element((np.ones(shape), np.ones(1)))


@pytest.mark.regression("lowrank-validation")
def test_low_rank_respects_real_storage():
    R = sc.HermitianSpace(2, ctx=sc.Context(sc.NumpyOps(), np.float64))
    with pytest.raises(sc.SpaceValidationError):
        R.element((np.array([[1.], [1j]]), np.ones(1)))


@pytest.mark.regression("element-domain-geometry")
def test_operator_rejects_element_from_different_geometry():
    ctx = sc.Context(sc.NumpyOps(), np.float64)
    X = sc.DenseCoordinateSpace((2,), ctx)
    Y = sc.DenseCoordinateSpace((2,), ctx, geometry=sc.WeightedInnerProduct(ctx.asarray([1., 2.])))
    with pytest.raises(sc.SpaceValidationError, match="Expected an element of"):
        sc.IdentityLinOp(X) @ Y.zeros()


@pytest.mark.regression("lowrank-real-scalar")
def test_lowrank_scaling_by_complex_typed_real_scalar_keeps_real_weights():
    """Regression `lowrank-real-scalar`: (2+0j) * x must stay a valid low-rank element."""
    import numpy as np
    import spacecore as sc

    ctx = sc.Context(sc.NumpyOps(), np.complex128)
    H = sc.HermitianSpace(2, ctx=ctx)
    x = H.element((ctx.asarray([[1], [0]]), np.ones(1)))
    y = (2 + 0j) * x
    assert not np.iscomplexobj(y.payload.d)
    H.element(y.value)  # reconstructs: the factors are still valid
    np.testing.assert_allclose(H.densify(y).value, 2 * H.densify(x).value)


def test_lowrank_unchecked_complex_scaling_is_not_coerced():
    """At check_level='none' an inadmissible (1+2j) is not silently turned into a real weight."""
    import numpy as np
    import spacecore as sc

    ctx = sc.Context(sc.NumpyOps(), np.complex128)
    H = sc.HermitianSpace(2, ctx=ctx, check_level="none")
    x = H.element((ctx.asarray([[1], [0]]), np.ones(1)))
    assert ((1 + 2j) * x).payload.d[0] == 1 + 2j


def test_lowrank_traced_complex_scaling_is_not_coerced():
    """Under jax.jit the scalar is not provably real, so its imaginary part is kept."""
    jax = pytest.importorskip("jax")
    import numpy as np
    import spacecore as sc

    cdtype = np.complex128 if jax.config.read("jax_enable_x64") else np.complex64
    ctx = sc.Context(sc.JaxOps(), cdtype)
    H = sc.HermitianSpace(2, ctx=ctx)
    x = H.element((ctx.asarray([[1], [0]]), jax.numpy.asarray([1.0])))
    d = jax.jit(lambda s: (s * x).payload.d)(jax.numpy.asarray(1 + 2j))
    assert complex(d[0]) == 1 + 2j


@pytest.mark.regression("lowrank-validation")
@pytest.mark.covers("Factors")
@pytest.mark.parametrize("foreign_factor", ["U", "d"])
def test_low_rank_rejects_a_factor_from_another_backend(H, foreign_factor):
    torch = pytest.importorskip("torch")
    U, d = np.ones((H.n, 1), dtype=complex), np.ones(1)
    if foreign_factor == "U":
        U = torch.as_tensor(U)
    else:
        d = torch.as_tensor(d)
    with pytest.raises(sc.SpaceValidationError, match="dense"):
        H.element((U, d))


def _representation_cases():
    ctx = sc.Context(sc.NumpyOps(), np.complex128)
    space = sc.HermitianSpace(2, ctx=ctx)
    U = ctx.asarray([[1., 1j], [1j, 2.]])
    d = np.array([1.5, -.5])
    matrix = (U * d) @ U.conj().T
    return [
        GeneratedCase(space.element(matrix.copy()), {"matrix": matrix}, id="dense"),
        GeneratedCase(space.element((U, d)), {"matrix": matrix}, id="signed-factors"),
    ]


@pytest.mark.parametrize("case", _representation_cases(), ids=lambda case: case.id)
@pytest.mark.covers("Element", "Element.value", "Element.__truediv__",
                   "Element.tree_flatten", "Element.tree_unflatten",
                   "HermitianSpace.element", "HermitianSpace.densify",
                   "Algebraic.__add__", "Algebraic.__radd__", "Algebraic.__sub__", "Algebraic.__rsub__",
                   "Algebraic.__mul__", "Algebraic.__rmul__", "Algebraic.__neg__",
                   "Algebraic.__matmul__", "Algebraic.__rmatmul__")
def test_stored_representation_obeys_member_and_algebra_contracts(case):
    x, matrix = case.obj, case.reference["matrix"]
    space = x.space
    assert x.value is x.payload
    children, aux = x.tree_flatten()
    rebuilt = type(x).tree_unflatten(aux, children)
    assert type(rebuilt) is type(x) and rebuilt.space is space and rebuilt.payload is x.payload
    np.testing.assert_allclose(space.densify(rebuilt).value, matrix)
    assert 0 + x is x
    for result, expected in ((x + x, 2 * matrix), (x - x, np.zeros_like(matrix)),
                             (0 - x, -matrix), (-x, -matrix), (.5 * x, .5 * matrix),
                             (x * 3, 3 * matrix), (x / 2, .5 * matrix),
                             (x.__rmatmul__(sc.IdentityLinOp(space)), matrix)):
        assert isinstance(result.payload, sc.Factors) == isinstance(x.payload, sc.Factors)
        np.testing.assert_allclose(space.densify(result).value, expected, atol=1e-12)
    with pytest.raises(TypeError):
        _ = x @ object()
