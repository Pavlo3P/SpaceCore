"""Spaces: families implement ``_*_core``; every public operation is the checked wrapper."""
import numpy as np
import pytest

import spacecore as sc


def _ctx():
    return sc.Context(sc.NumpyOps(), dtype=np.float64)


def test_a_core_operation_keeps_the_base_checks():
    class _Space(sc.DenseVectorSpace):
        def _axpy_core(self, a, x, y):
            return a * x + y

    X = _Space((2,), _ctx())
    x = X.element(np.ones(2))
    np.testing.assert_allclose(X.axpy(2.0, x, x).value, [3.0, 3.0])
    with pytest.raises(sc.SpaceValidationError, match="Expected an element"):
        X.axpy(2.0, np.ones(2), np.ones(2))
    with pytest.raises(sc.SpaceValidationError):
        X.element(np.ones(3))


def test_a_real_space_rejects_a_non_real_multiplier():
    X = sc.DenseVectorSpace((2,), _ctx())
    x = X.element(np.ones(2))
    for operation in (lambda: X.scale(1j, x), lambda: X.axpy(1j, x, x)):
        with pytest.raises(sc.SpaceValidationError, match="non-real scalar"):
            operation()


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
def test_scale_and_axpy_reject_promoted_results_and_vector_multipliers(dtype):
    ctx = sc.Context(sc.NumpyOps(), dtype=dtype)
    X = sc.DenseVectorSpace((2,), ctx, check_level="cheap")
    x = X.ones()
    for op in (lambda a: X.scale(a, x), lambda a: X.axpy(a, x, x)):
        with pytest.raises(sc.SpaceValidationError, match="dtype"):
            op(np.float64(2))
        with pytest.raises(sc.SpaceValidationError, match="scalar multiplier"):
            op(ctx.asarray([1., 2.]))
    assert X.scale(2., x).value.dtype == dtype


def test_scaling_cannot_promote_factor_weights_out_of_the_space():
    ctx = sc.Context(sc.NumpyOps(), dtype=np.float32)
    H = sc.HermitianSpace(2, ctx, check_level="standard")
    x = H.element((ctx.asarray([[1.], [0.]]), ctx.asarray([1.])))
    with pytest.raises(sc.SpaceValidationError, match="dtype"):
        H.scale(np.float64(2), x)


def test_riesz_maps_take_an_element_and_the_stack_takes_a_batch():
    ctx = _ctx()
    X = sc.DenseCoordinateSpace((2,), ctx, geometry=sc.WeightedInnerProduct(ctx.asarray([2.0, 5.0])))
    np.testing.assert_allclose(X.riesz(X.element(np.ones(2))), [2.0, 5.0])
    np.testing.assert_allclose(X.stacked(3).riesz_inverse(np.ones((3, 2))).value, np.tile([0.5, 0.2], (3, 1)))
    with pytest.raises(sc.SpaceValidationError):
        X.riesz_inverse(np.ones((3, 2)))
    with pytest.raises(sc.SpaceValidationError):
        X.element(np.ones(3))
    for operation in (X.riesz, X.norm):
        with pytest.raises(sc.SpaceValidationError, match="Expected an element"):
            operation(np.ones(2))


def test_coordinate_operations_check_elements_and_batches():
    X = sc.DenseCoordinateSpace((2,), _ctx())
    xs = X.stacked(4).element(np.ones((4, 2)))
    with pytest.raises(sc.SpaceValidationError, match="Expected an element"):
        X.flatten(np.ones(2))
    with pytest.raises(sc.SpaceValidationError, match="Expected an element of a stack"):
        X.flatten_batch(np.ones((4, 2)))
    with pytest.raises(sc.SpaceValidationError):
        X.stacked(4).element(np.ones((4, 3)))
    with pytest.raises(sc.SpaceValidationError, match="Expected an element of a stack"):
        X.add_batch(xs, np.ones((4, 2)))
    with pytest.raises(sc.SpaceValidationError, match="non-real scalar"):
        X.scale_batch(1j, xs)
    np.testing.assert_allclose(X.vpair(np.ones(2), X.stacked(3).element(np.ones((3, 2)))), [2.0, 2.0, 2.0])


def test_internal_paths_call_cores_not_public_operations(monkeypatch):
    X = sc.DenseCoordinateSpace((2,), _ctx())
    A = sc.DenseLinOp(X.ctx.asarray(np.eye(2)), X, X, X.ctx)
    for name in ("flatten", "unflatten"):
        monkeypatch.setattr(type(X), name, lambda *a, **k: pytest.fail("public op called internally"))
    np.testing.assert_allclose(A.apply(X.element(X.ctx.asarray([1.0, 2.0]))).value, [1.0, 2.0])


def test_jordan_operations_check_and_stacks_use_the_base_core():
    ctx = _ctx()
    H = sc.HermitianSpace(2, ctx=ctx)
    with pytest.raises(sc.SpaceValidationError, match="Expected an element"):
        H.jordan(H.element(np.eye(2)), np.eye(2))
    with pytest.raises(sc.SpaceValidationError):
        H.element(np.ones((2, 3)))
    with pytest.raises(sc.SpaceValidationError):
        H.element(np.array([[1.0, 2.0], [0.0, 1.0]]))  # not Hermitian
    S = sc.StackedSpace(H, 3, ctx=ctx)
    x = S.element(ctx.asarray(np.stack([np.diag([1.0, 2.0]), np.diag([3.0, 4.0]), np.eye(2)])))
    np.testing.assert_allclose(S.spectrum(x), [[1.0, 2.0], [3.0, 4.0], [1.0, 1.0]])
    np.testing.assert_allclose(S.trace(x), 3.0 + 7.0 + 2.0)


class _ScalarJordan(sc.RealField, sc.EuclideanJordanAlgebraSpace):
    """The real line with ordinary multiplication as its Jordan product."""

    _unit_core = sc.RealField._ones_core

    def _jordan_core(self, x, y):
        return x * y

    def _spectrum_core(self, x):
        return self.ops.reshape(x, (1,))

    def _spectral_decompose_core(self, x):
        return self._spectrum_core(x), None

    def _from_spectrum_core(self, eigvals, frame=None):
        return eigvals[0]


@pytest.mark.covers("RealField.stacked", "InnerProductSpace.stacked", "VectorSpace.stacked")
def test_real_scalar_stack_membership_and_inner_product():
    field = sc.RealField(_ctx(), check_level="standard")
    stack = field.stacked(2)
    x = stack.element(field.ctx.asarray([2., -3.]))
    np.testing.assert_allclose(stack.add(x, x).value, [4., -6.])
    np.testing.assert_allclose(stack.inner(x, x), 13.)
    with pytest.raises(sc.SpaceValidationError):
        stack.check_member(field.ctx.asarray([2.]))


@pytest.mark.covers("JordanAlgebraSpace.stacked", "EuclideanJordanAlgebraSpace.stacked")
def test_noncoordinate_jordan_stack_uses_the_base_geometry():
    line = _ScalarJordan(_ctx())
    stack = line.stacked(2)
    x, y = line.ctx.asarray([2., -3.]), line.ctx.asarray([4., 1.])
    np.testing.assert_allclose(
        stack.inner(stack.element(x), stack.element(y)), sum(line.inner(a, b) for a, b in zip(x, y))
    )
