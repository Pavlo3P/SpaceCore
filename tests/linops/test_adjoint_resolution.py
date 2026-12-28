"""Adjoint hooks of user-defined LinOps on distinct weighted spaces."""
import warnings

import numpy as np
import pytest

import spacecore as sc


_A = np.array([[1j, 2], [3, -1j], [1 + 1j, 4]])
_WX, _WY = np.array([2., 5.]), np.array([3., 7., 11.])


class _Forward(sc.LinOp):
    _fields = ("dom", "cod")

    def _apply_core(self, x):
        return _A @ x


class _Euclidean(_Forward):
    def _euclidean_rapply_core(self, y):
        return _A.conj().T @ y


class _Batched(_Euclidean):
    batch_calls = 0

    def _euclidean_rvapply_core(self, ys):
        self.batch_calls += 1
        return ys @ _A.conj()


class _Metric(_Forward):
    def _rapply_core(self, y):
        return (_A.conj().T @ (_WY * y)) / _WX


@pytest.fixture
def weighted(numpy_complex_ctx):
    ctx = numpy_complex_ctx
    X = sc.DenseCoordinateSpace((2,), ctx, geometry=sc.WeightedInnerProduct(ctx.asarray(_WX)))
    Y = sc.DenseCoordinateSpace((3,), ctx, geometry=sc.WeightedInnerProduct(ctx.asarray(_WY)))
    return X, Y


@pytest.mark.parametrize("cls", [_Euclidean, _Batched, _Metric])
def test_weighted_adjoint_and_view(cls, weighted):
    X, Y = weighted
    ctx = X.ctx
    op = cls(X, Y)
    ys = ctx.asarray([[1, 2j, -3], [4j, -5, 6]])
    expected = (ys * _WY) @ _A.conj() / _WX
    y, block = Y.element(ys[0]), Y.stacked(2).element(ys)

    np.testing.assert_allclose(op.rapply(y).value, expected[0])
    np.testing.assert_allclose(op.H.apply(y).value, expected[0])
    np.testing.assert_allclose(op.rvapply(block).value, expected)
    np.testing.assert_allclose(op.H.vapply(block).value, expected)
    np.testing.assert_allclose((op.H @ op).apply(X.element(expected[0])).value,
                               (_A.conj().T @ (_WY * (_A @ expected[0]))) / _WX)
    if cls is _Batched:
        assert op.batch_calls == 2


@pytest.mark.parametrize("method", ["rapply", "rvapply"])
def test_conflicting_adjoint_hooks_rejected(method, dense_vector_space):
    hooks = {f"_{prefix}{method}_core": _Forward._apply_core for prefix in ("", "euclidean_")}
    with pytest.raises(TypeError, match=method):
        cls = type("Ambiguous", (_Forward,), hooks)
        cls(dense_vector_space, dense_vector_space)


def test_forward_only_operator(weighted):
    X, Y = weighted
    x = X.element(X.ctx.asarray([1j, 2]))
    for op in (_Forward(X, Y), sc.MatrixFreeLinOp(lambda x: _A @ x, None, X, Y, check_level="strict")):
        np.testing.assert_allclose(op.apply(x).value, _A @ x.value)
        with pytest.raises(NotImplementedError):
            op.rapply(op.apply(x))
    with pytest.raises(ValueError, match="hermitian=True"):
        sc.MatrixFreeLinOp(lambda x: _A @ x, None, X, Y, hermitian=True, check_level="strict")


@pytest.mark.covers("MatrixFreeLinOp.rapply_fn", "MatrixFreeLinOp.rvapply_fn")
@pytest.mark.parametrize("scalar_metric", [True, False])
def test_matrix_free_independent_actions_and_rebuild(weighted, scalar_metric):
    X, Y = weighted
    if scalar_metric:
        scalar = _Metric(X, Y)._rapply_core
        kwargs = dict(euclidean_rvapply=lambda ys: ys @ _A.conj())
    else:
        scalar = None
        kwargs = dict(euclidean_rapply=lambda y: _A.conj().T @ y,
                      rvapply=lambda ys: (ys * _WY) @ _A.conj() / _WX)
    op = sc.MatrixFreeLinOp(lambda x: _A @ x, scalar, X, Y, check_level="strict", **kwargs)
    ys = X.ctx.asarray([[1, 2j, -3], [4j, -5, 6]])
    expected = (ys * _WY) @ _A.conj() / _WX
    rebuilt = op.tree_unflatten(*reversed(op.tree_flatten()))
    np.testing.assert_allclose(rebuilt.rapply(Y.element(ys[0])).value, expected[0])
    np.testing.assert_allclose(rebuilt.rvapply(Y.stacked(2).element(ys)).value, expected)
    np.testing.assert_allclose(rebuilt.rapply_fn(ys[0]), expected[0])
    np.testing.assert_allclose(rebuilt.rvapply_fn(ys), expected)


def test_matrix_free_metric_advisory_only_at_initial_construction(weighted):
    X, Y = weighted
    with pytest.warns(UserWarning, match="metric adjoint"):
        op = sc.MatrixFreeLinOp(lambda x: _A @ x, _Metric(X, Y)._rapply_core, X, Y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        op.tree_unflatten(*reversed(op.tree_flatten()))
        op.convert(sc.Context(sc.NumpyOps(), np.complex64))


def test_matrix_free_rejects_duplicate_actions(weighted):
    X, Y = weighted
    def action(x):
        return x

    with pytest.raises(TypeError, match="rapply"):
        sc.MatrixFreeLinOp(action, action, X, Y, euclidean_rapply=action)
    with pytest.raises(TypeError, match="rvapply"):
        sc.MatrixFreeLinOp(action, None, X, Y, rvapply=action, euclidean_rvapply=action)
    with pytest.raises(TypeError, match="euclidean_adjoint"):
        sc.MatrixFreeLinOp(action, action, X, Y, euclidean_adjoint=True, euclidean_rapply=action)
