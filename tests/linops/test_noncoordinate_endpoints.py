"""Linear operators need coordinates only for coordinate operations."""
import numpy as np
import pytest

from tests._helpers import to_numpy
from tests.linalg._helpers import backend_params, make_ctx
from tests.linalg.test_native_krylov import Pair, PairSpace

from spacecore import Context, NumpyOps, DenseCoordinateSpace
from spacecore._batching import _batched_inner
from spacecore import CapabilityError
from spacecore.linop import IdentityLinOp, MatrixFreeLinOp, ZeroLinOp
from spacecore.linop._algebra import _same_space_for_algebra
from spacecore.linop._metric import _metric_is_hermitian_by_basis, metric_rapply
from spacecore.space.base import CoordinateSpace, InnerProduct, InnerProductSpace, VectorSpace
from spacecore.space._capabilities import (
    _CAP_BATCH, _CAP_COORDINATE, _space_capabilities, probe_element,
    registry_key, require,
)


class ArraySpace(VectorSpace):
    """Array-backed vectors with no public coordinate or geometry surface."""

    def _zeros_core(self):
        return self.ctx.asarray([0., 0.])

    def _add_core(self, x, y):
        return x + y

    def _scale_core(self, a, x):
        return a * x

    def _convert(self, new_ctx):
        return type(self)(new_ctx, check_level=self.check_level)


class DiagonalGeometry(InnerProduct):
    def __init__(self, weights):
        self.weights = np.asarray(weights)

    def inner(self, ops, x, y):
        return ops.vdot(x, self.weights * y)

    def riesz(self, ops, x):
        return self.weights * x

    def riesz_inverse(self, ops, x):
        return x / self.weights


class MetricArraySpace(ArraySpace, InnerProductSpace):
    def _ones_core(self):
        """Deterministic non-zero probe element; no coordinate surface needed."""
        return self.ctx.asarray([1., 1.])

    def __init__(self, ctx, weights=(2., 5.), check_level=None):
        super().__init__(ctx, check_level=check_level)
        self.geometry = DiagonalGeometry(weights)

    def _eq_algebra(self, other):
        return super()._eq_algebra(other) and np.array_equal(
            self.geometry.weights, other.geometry.weights
        )

    def _convert(self, new_ctx):
        return type(self)(new_ctx, self.geometry.weights, self.check_level)


@pytest.fixture(params=['none', 'standard', 'strict'])
def example(request):
    ctx = Context(NumpyOps(), dtype=np.float64)
    dom = MetricArraySpace(ctx, (2., 5.), request.param)
    cod = MetricArraySpace(ctx, (3., 7.), request.param)
    matrix = np.array([[1., 2.], [-3., 4.]])
    op = MatrixFreeLinOp(
        lambda x: matrix @ x, lambda y: matrix.T @ y, dom, cod,
        euclidean_adjoint=True, check_level=request.param,
    )
    return op, matrix


def test_noncoordinate_algebra_and_metric_adjoint(example):
    op, matrix = example
    x = op.domain.element(np.array([1., -2.]))
    y = op.codomain.element(np.array([3., 4.]))
    expected = (matrix.T @ (op.codomain.geometry.weights * y.value)) / op.domain.geometry.weights
    assert isinstance(op.domain, VectorSpace)
    assert isinstance(op.domain, InnerProductSpace)
    assert not isinstance(op.domain, CoordinateSpace)
    for name in ('shape', 'size', 'flatten', 'unflatten'):
        assert not hasattr(op.domain, name)
    np.testing.assert_allclose(op.apply(x).value, matrix @ x.value)
    np.testing.assert_allclose(op.rapply(y).value, expected)
    np.testing.assert_allclose(op.H.apply(y).value, expected)
    np.testing.assert_allclose(op.H.rapply(x).value, matrix @ x.value)
    np.testing.assert_allclose((op + op).apply(x).value, 2 * (matrix @ x.value))
    np.testing.assert_allclose((op + op).rapply(y).value, 2 * expected)
    np.testing.assert_allclose((3 * op).apply(x).value, 3 * (matrix @ x.value))
    np.testing.assert_allclose((op * 3).rapply(y).value, 3 * expected)
    np.testing.assert_allclose((op.H @ op).apply(x).value, op.rapply(op.apply(x)).value)
    np.testing.assert_allclose((op.H @ op).rapply(x).value, op.rapply(op.apply(x)).value)
    np.testing.assert_allclose(op.codomain.inner(op.apply(x), y), op.domain.inner(x, op.rapply(y)))
    assert not np.allclose(expected, matrix.T @ y.value)
    assert _metric_is_hermitian_by_basis(op.H @ op) is None


@pytest.fixture(params=['original', 'scaled', 'sum', 'composed', 'adjoint', 'zero', 'identity'])
def algebra_op(example, request):
    op, _ = example
    return {
        'original': op, 'scaled': 2 * op, 'sum': op + op,
        'composed': op.H @ op, 'adjoint': op.H,
        'zero': ZeroLinOp(op.domain, op.codomain, check_level=op.check_level),
        'identity': IdentityLinOp(op.domain, check_level=op.check_level),
    }[request.param]


@pytest.mark.parametrize('method', ['to_dense', 'to_matrix'])
def test_materialization_requires_coordinates(algebra_op, method):
    with pytest.raises(CapabilityError, match='CoordinateSpace'):
        getattr(algebra_op, method)()


@pytest.mark.parametrize(('batch', 'single'), [('vapply', 'apply'), ('rvapply', 'rapply')])
def test_noncoordinate_batch_matches_individual_actions(algebra_op, batch, single):
    rows = np.array([[1., -2.], [3., 4.], [-1., 0.]])
    space = algebra_op.domain if single == 'apply' else algebra_op.codomain
    expected = np.stack([getattr(algebra_op, single)(space.element(row)).value for row in rows])
    block = space.stacked(len(rows)).element(rows)
    np.testing.assert_allclose(getattr(algebra_op, batch)(block).value, expected)


@pytest.mark.parametrize(('backend', 'dtype'), backend_params())
def test_native_pair_block_actions(backend, dtype):
    ctx = make_ctx(backend, dtype, check_level='none')
    X = PairSpace(ctx)

    def forward(x):
        u, v = x.tail
        return Pair(x.head + u, ctx.ops.stack((2 * x.head - v, 3 * u)))

    def adjoint(y):
        s, t = y.tail
        return Pair(y.head + s, ctx.ops.stack((2 * y.head + 3 * t, -s)))

    A = MatrixFreeLinOp(forward, adjoint, X, X, euclidean_adjoint=False)

    def both(rows):
        return A.vapply(rows), A.rvapply(rows)

    actions = [both]
    if backend == 'jax':
        import jax
        actions.append(jax.jit(both))
    elif backend == 'torch':
        import torch
        torch.compiler.reset()
        actions.append(torch.compile(both, fullgraph=True))

    rows = Pair(ctx.asarray([1., -2., .5]), ctx.asarray([[1., 2.], [3., 4.], [-1., 0.]]))
    for action in actions:
        for n in (3, 0):
            block = Pair(rows.head[:n], rows.tail[:n])
            for output, single in zip(action(X.stacked(n).element(block)), (A.apply, A.rapply)):
                assert output.space == X.stacked(n)
                result = output.value
                assert isinstance(result, Pair)
                expected = [single(X.element(Pair(block.head[i], block.tail[i]))).value for i in range(n)]
                np.testing.assert_allclose(to_numpy(result.head), [to_numpy(y.head) for y in expected])
                np.testing.assert_allclose(to_numpy(result.tail),
                                           np.array([to_numpy(y.tail) for y in expected]).reshape(n, 2))


@pytest.mark.parametrize("n", [0, 3])
def test_zero_actions_preserve_native_pair_stack(numpy_ctx, n):
    X = PairSpace(numpy_ctx)
    stack = X.stacked(n)
    rows = stack.element(Pair(np.ones(n), np.ones((n, 2))))
    zero = ZeroLinOp(X, X)
    for action in (zero.vapply, zero.rvapply):
        result = action(rows)
        assert result.space == stack
        assert isinstance(result.value, Pair)
        np.testing.assert_array_equal(result.value.head, np.zeros(n))
        np.testing.assert_array_equal(result.value.tail, np.zeros((n, 2)))


def test_explicit_batch_callbacks_on_noncoordinate_spaces(example):
    op, matrix = example
    adjoint = matrix.T * op.codomain.geometry.weights / op.domain.geometry.weights[:, None]
    calls = []

    def forward(rows):
        calls.append('forward')
        return rows @ matrix.T

    def reverse(rows):
        calls.append('reverse')
        return rows @ adjoint.T

    batch_op = MatrixFreeLinOp(
        op._apply_core, op._rapply_core, op.domain, op.codomain,
        vapply=forward, rvapply=reverse, euclidean_adjoint=False, check_level=op.check_level,
    )
    rows = np.array([[1., -2.], [3., 4.], [-1., 0.]])
    xs = op.domain.stacked(len(rows)).element(rows)
    ys = op.codomain.stacked(len(rows)).element(rows)
    np.testing.assert_allclose(batch_op.vapply(xs).value, np.stack([op.apply(op.domain.element(row)).value for row in rows]))
    np.testing.assert_allclose(batch_op.rvapply(ys).value, np.stack([op.rapply(op.codomain.element(row)).value for row in rows]))
    assert calls == ['forward', 'reverse']


@pytest.mark.parametrize('missing_endpoint', ['domain', 'codomain'])
def test_plain_vector_space_forward_works_but_adjoint_requires_inner(missing_endpoint):
    ctx = Context(NumpyOps(), dtype=np.float64)
    plain, metric = ArraySpace(ctx), MetricArraySpace(ctx)
    dom, cod = (plain, metric) if missing_endpoint == 'domain' else (metric, plain)
    op = MatrixFreeLinOp(lambda x: 2 * x, lambda y: 2 * y, dom, cod, rvapply=lambda ys: 2 * ys)
    x = np.array([1., 2.])
    np.testing.assert_array_equal(op.apply(dom.element(x)).value, 2 * x)
    with pytest.raises(CapabilityError, match='InnerProductSpace'):
        op.rapply(cod.element(x))
    with pytest.raises(CapabilityError, match='InnerProductSpace'):
        op.rvapply(cod.stacked(2).element(np.stack([x, x])))
    with pytest.raises(CapabilityError, match='InnerProductSpace'):
        metric_rapply(dom, cod, lambda y: y, x)


def test_require_names_space_capability_and_operation():
    space = ArraySpace(Context(NumpyOps(), dtype=np.float64))
    with pytest.raises(CapabilityError, match='probe.*CoordinateSpace.*ArraySpace'):
        require(space, _CAP_COORDINATE, 'probe')
    require(space, _CAP_BATCH, 'vapply')
    require(space, VectorSpace, 'add')
    with pytest.raises(CapabilityError, match='CoordinateSpace'):
        _batched_inner(space, np.ones((2, 2)), np.ones((2, 2)))
    assert _space_capabilities(space) == frozenset()
    assert CoordinateSpace in _space_capabilities(DenseCoordinateSpace((2,), space.ctx))


def test_algebra_compatibility_does_not_inspect_shape():
    ctx = Context(NumpyOps(), dtype=np.float64)
    assert not _same_space_for_algebra(MetricArraySpace(ctx, (2., 5.)), MetricArraySpace(ctx, (3., 7.)))


def test_strict_probe_runs_on_noncoordinate_space_and_catches_a_wrong_adjoint():
    """A space with `ones` is probed even without coordinates (finding 1)."""
    ctx = Context(NumpyOps(), dtype=np.float64)
    dom, cod = MetricArraySpace(ctx, (2., 5.)), MetricArraySpace(ctx, (3., 7.))
    matrix = np.array([[1., 2.], [-3., 4.]])
    assert not isinstance(dom, CoordinateSpace)

    # The coordinate transpose is *not* the metric adjoint on this geometry, and
    # euclidean_adjoint=False asserts that it is. Strict checks must catch that.
    with pytest.raises(ValueError, match='adjoint consistency check failed'):
        MatrixFreeLinOp(
            lambda x: matrix @ x, lambda y: matrix.T @ y, dom, cod,
            euclidean_adjoint=False, check_level='strict',
        )

    # The wrapped coordinate adjoint is correct, so the same probe passes.
    MatrixFreeLinOp(
        lambda x: matrix @ x, lambda y: matrix.T @ y, dom, cod,
        euclidean_adjoint=True, check_level='strict',
    )


def test_strict_probe_skipped_when_no_element_can_be_built():
    """A bare VectorSpace offers only zeros, so the probe is skipped, not crashed."""
    ctx = Context(NumpyOps(), dtype=np.float64)

    class NoOnes(MetricArraySpace):
        _ones_core = None   # withdraw the capability

    dom = NoOnes(ctx, (2., 5.))
    assert probe_element(dom, dom.ctx.ops, dom.dtype) is None
    MatrixFreeLinOp(
        lambda x: 2. * x, lambda y: 2. * y, dom, dom,
        euclidean_adjoint=False, check_level='strict',
    )


def test_registry_key_strips_non_dispatch_capabilities():
    """Registry lookup survives a capability that does not select a class (finding 2)."""
    ctx = Context(NumpyOps(), dtype=np.float64)
    leaf = DenseCoordinateSpace((2,), ctx)
    caps = _space_capabilities(leaf)

    assert CoordinateSpace in caps
    assert registry_key(caps) == registry_key(caps - {CoordinateSpace})
    # Dispatch still reaches the inner-product specialization rather than the base.
    assert isinstance(leaf.stacked(3), InnerProductSpace)


def test_capability_error_is_public():
    """Callers catch it, so it is exported rather than reached through a private module."""
    import spacecore
    import spacecore.space

    assert spacecore.CapabilityError is CapabilityError
    assert spacecore.space.CapabilityError is CapabilityError
    assert "CapabilityError" in spacecore.__all__
