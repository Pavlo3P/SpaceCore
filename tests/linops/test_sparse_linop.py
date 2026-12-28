"""Tests for :class:`spacecore.SparseLinOp` — sparse coordinate matrix operator.

Checklist item 12:

* Construction + Euclidean forward/adjoint action (``apply`` / ``rapply``),
  with ``to_dense`` / ``to_matrix`` materialization.
* Rectangular and tensor-shaped Euclidean behavior with batched
  ``vapply`` / ``rvapply`` matching per-row application.
* Complex spaces use the conjugate transpose on ``rapply``.
* Subclasses of ``VectorSpace`` are accepted; coordinate product spaces
  (``TreeSpace``) are accepted on both domain and codomain.
* The stored sparse matrix ``A`` is the exact object supplied at
  construction (no copy / conversion); ``to_sparse`` returns it; the
  transpose is cached so repeated ``rapply`` does not retranspose.
* Weighted and general (non-Euclidean) metric adjoint identity:
  ``<A x, y>_cod == <x, A* y>_dom``.
* Product spaces missing Riesz maps are rejected with a ``Riesz maps``
  message.
* ``convert`` preserves the action while converting sparse storage dtype
  and keeping the space types.
* Batched lifting fast paths (with checks disabled) match the raw sparse
  matrix products.
* JAX jit of ``apply`` / ``rapply`` when jax is available.
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sps

import spacecore as sc

from tests._helpers import has_jax, jax_real_dtype, to_numpy


def _assert_adjoint_identity(op, x, y):
    lhs = op.codomain.inner(op.apply(x), y)
    rhs = op.domain.inner(x, op.rapply(y))
    np.testing.assert_allclose(to_numpy(lhs), to_numpy(rhs))


# ===========================================================================
# Construction + Euclidean forward / adjoint action
# ===========================================================================
class TestEuclideanAction:
    def test_construct_apply_rapply_and_materialize(self, numpy_ctx):
        ctx = numpy_ctx
        dom = sc.DenseCoordinateSpace((2,), ctx)
        cod = sc.DenseCoordinateSpace((3,), ctx)
        dense = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        op = sc.SparseLinOp(ctx.assparse(dense), dom, cod, ctx)

        x = dom.element(ctx.asarray([7.0, 8.0]))
        y = cod.element(ctx.asarray([1.0, -1.0, 2.0]))

        np.testing.assert_allclose(to_numpy(op.apply(x).value), dense @ x.value)
        np.testing.assert_allclose(to_numpy(op.rapply(y).value), dense.T @ y.value)
        np.testing.assert_allclose(to_numpy(op.to_dense()), dense)
        np.testing.assert_allclose(to_numpy(op.to_matrix()), dense)

    def test_rectangular_batched_apply_and_rapply(self, numpy_ctx):
        ctx = numpy_ctx
        dom = sc.DenseCoordinateSpace((2,), ctx)
        cod = sc.DenseCoordinateSpace((3,), ctx)
        dense = np.array([[1.0, -2.0], [3.0, 0.5], [0.25, 4.0]])
        op = sc.SparseLinOp(ctx.assparse(dense), dom, cod, ctx)

        xs = ctx.asarray([[1.0, 2.0], [-3.0, 4.0], [0.5, -1.5]])
        ys = ctx.asarray([[2.0, -1.0, 0.5], [1.5, 3.0, -2.0]])

        assert op.to_dense().shape == (3, 2)
        assert op.to_matrix().shape == (3, 2)
        np.testing.assert_allclose(to_numpy(op.apply(dom.element(xs[0])).value), dense @ np.asarray(xs[0]))
        np.testing.assert_allclose(to_numpy(op.rapply(cod.element(ys[0])).value), dense.T @ np.asarray(ys[0]))
        forward = op.vapply(dom.stacked(len(xs)).element(xs))
        reverse = op.rvapply(cod.stacked(len(ys)).element(ys))
        for i in range(xs.shape[0]):
            np.testing.assert_allclose(forward.value[i], op.apply(dom.element(xs[i])).value)
        for i in range(ys.shape[0]):
            np.testing.assert_allclose(reverse.value[i], op.rapply(cod.element(ys[i])).value)

    def test_tensor_shaped_euclidean_behavior(self, numpy_ctx):
        ctx = numpy_ctx
        dom = sc.DenseCoordinateSpace((2, 2), ctx)
        cod = sc.DenseCoordinateSpace((3,), ctx)
        dense = np.array(
            [
                [1.0, -2.0, 0.5, 3.0],
                [0.25, 4.0, -1.0, 2.0],
                [3.0, 0.5, 2.0, -0.75],
            ]
        )
        op = sc.SparseLinOp(ctx.assparse(dense), dom, cod, ctx)
        x = dom.element(ctx.asarray([[1.0, 2.0], [-3.0, 0.5]]))
        y = cod.element(ctx.asarray([2.0, -1.0, 0.25]))
        xs = ctx.asarray([[[1.0, 0.0], [2.0, -1.0]], [[0.5, 3.0], [-2.0, 1.5]]])
        ys = ctx.asarray([[2.0, -1.0, 0.25], [0.5, 3.0, -2.0]])

        np.testing.assert_allclose(to_numpy(op.apply(x).value), dense @ x.value.reshape(-1))
        np.testing.assert_allclose(
            to_numpy(op.rapply(y).value), (dense.T @ y.value).reshape((2, 2))
        )
        forward = op.vapply(dom.stacked(len(xs)).element(xs))
        reverse = op.rvapply(cod.stacked(len(ys)).element(ys))
        for i in range(xs.shape[0]):
            np.testing.assert_allclose(forward.value[i], op.apply(dom.element(xs[i])).value)
        for i in range(ys.shape[0]):
            np.testing.assert_allclose(reverse.value[i], op.rapply(cod.element(ys[i])).value)


# ===========================================================================
# Complex conjugate-transpose adjoint
# ===========================================================================
class TestComplexAdjoint:
    def test_complex_rapply_uses_conjugate_transpose(self, numpy_complex_ctx):
        ctx = numpy_complex_ctx
        dom = sc.DenseCoordinateSpace((2,), ctx)
        cod = sc.DenseCoordinateSpace((2,), ctx)
        dense = np.array(
            [[1.0 + 2.0j, 3.0 - 1.0j], [-2.0j, 4.0 + 0.5j]],
            dtype=np.complex128,
        )
        op = sc.SparseLinOp(ctx.assparse(dense), dom, cod, ctx)
        y = cod.element(ctx.asarray([1.0 - 1.0j, 2.0 + 0.25j]))

        np.testing.assert_allclose(to_numpy(op.rapply(y).value), dense.conj().T @ y.value)


# ===========================================================================
# Space acceptance: subclasses and coordinate product spaces
# ===========================================================================
class TestSpaceAcceptance:
    def test_accepts_euclidean_vector_space_subclass(self, numpy_ctx):
        ctx = numpy_ctx

        class WeightedVectorSpace(sc.DenseCoordinateSpace):
            pass

        space = WeightedVectorSpace((2,), ctx)
        matrix = ctx.assparse([[1.0, 0.0], [0.0, 1.0]])
        op = sc.SparseLinOp(matrix, space, space, ctx)
        x = space.element(ctx.asarray([2.0, -1.0]))

        assert type(op.domain) is WeightedVectorSpace
        np.testing.assert_allclose(to_numpy(op.apply(x).value), to_numpy(x.value))
        np.testing.assert_allclose(to_numpy(op.rapply(x).value), to_numpy(x.value))

    def test_accepts_coordinate_product_spaces(self, numpy_ctx):
        ctx = numpy_ctx
        vector = sc.DenseCoordinateSpace((2,), ctx)
        product = sc.TreeSpace.from_leaf_spaces(
            (sc.DenseCoordinateSpace((1,), ctx), sc.DenseCoordinateSpace((1,), ctx)), ctx
        )
        matrix = ctx.assparse(np.eye(2))
        x_product = product.element((ctx.asarray([1.0]), ctx.asarray([-2.0])))
        x_vector = vector.element(ctx.asarray([0.5, 3.0]))

        to_vector = sc.SparseLinOp(matrix, product, vector, ctx)
        to_product = sc.SparseLinOp(matrix, vector, product, ctx)

        np.testing.assert_allclose(to_numpy(to_vector.apply(x_product).value), [1.0, -2.0])
        y = to_product.apply(x_vector).value
        np.testing.assert_allclose(to_numpy(y[0]), [0.5])
        np.testing.assert_allclose(to_numpy(y[1]), [3.0])

    def test_product_space_missing_riesz_maps_is_rejected(self, numpy_ctx):
        ctx = numpy_ctx

        class BrokenInnerProduct(sc.InnerProduct):
            def inner(self, ops, x, y):
                return ops.vdot(x, 2.0 * y)

        broken = sc.DenseCoordinateSpace((2,), ctx, geometry=BrokenInnerProduct())
        euclidean = sc.DenseCoordinateSpace((1,), ctx)
        product = sc.TreeSpace.from_leaf_spaces((broken, euclidean), ctx)

        with pytest.raises(TypeError, match="Riesz maps"):
            sc.SparseLinOp(ctx.assparse(np.eye(3)), product, product, ctx)


# ===========================================================================
# Stored sparse matrix: identity, no-copy, cached transpose
# ===========================================================================
class TestStoredMatrix:
    def test_A_and_to_sparse_return_stored_object(self, numpy_ctx):
        ctx = numpy_ctx
        dom = sc.DenseCoordinateSpace((2,), ctx)
        cod = sc.DenseCoordinateSpace((3,), ctx)
        matrix = sps.csr_matrix([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        op = sc.SparseLinOp(matrix, dom, cod, ctx)

        assert op.A is matrix
        assert op.to_sparse() is matrix

    def test_to_dense_matches_apply(self, numpy_ctx):
        ctx = numpy_ctx
        dom = sc.DenseCoordinateSpace((2,), ctx)
        cod = sc.DenseCoordinateSpace((3,), ctx)
        dense = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        op = sc.SparseLinOp(sps.csr_matrix(dense), dom, cod, ctx)

        np.testing.assert_allclose(to_numpy(op.to_dense()), dense)
        x = dom.element(ctx.asarray([7.0, 8.0]))
        matrix = to_numpy(op.to_dense()).reshape(
            (int(np.prod(op.codomain.shape)), int(np.prod(op.domain.shape)))
        )
        y_from_dense = matrix @ to_numpy(op.domain.flatten(x))
        y_from_apply = to_numpy(op.codomain.flatten(op.apply(x)))
        np.testing.assert_allclose(y_from_dense, y_from_apply)

    @pytest.mark.parametrize("weighted", [False, True])
    @pytest.mark.parametrize("dtype", [np.float64, np.complex128])
    def test_in_place_update_reaches_both_directions(self, weighted, dtype):
        # Including after a pickle round trip, which separates arrays that shared memory.
        import pickle

        ctx = sc.Context(sc.NumpyOps(), dtype)
        geometry = sc.WeightedInnerProduct(ctx.asarray([2.0, 3.0])) if weighted else None
        X = sc.DenseCoordinateSpace((2,), ctx, geometry=geometry)
        op = sc.SparseLinOp(sps.csr_matrix(ctx.asarray([[1.0, 2.0], [3.0, 4.0]])), X, X, ctx)
        x = X.element(ctx.asarray([1.0, 2.0]))
        y = X.element(ctx.asarray([-1.0, 0.5 + (1j if dtype is np.complex128 else 0.0)]))
        for restored in (op, pickle.loads(pickle.dumps(op))):
            restored.to_sparse().data *= 2
            np.testing.assert_allclose(restored.apply(x).value, restored.to_matrix() @ x.value)
            assert np.isclose(X.inner(restored.apply(x), y), X.inner(x, restored.rapply(y)))
            ys = X.stacked(1).element(y.value[None])
            np.testing.assert_allclose(restored.rvapply(ys).value[0], restored.rapply(y).value)

    def test_weighted_adjoint_reads_the_live_metric_after_pickling(self):
        import pickle

        ctx = sc.Context(sc.NumpyOps(), np.float64)
        X = sc.DenseCoordinateSpace((2,), ctx, geometry=sc.WeightedInnerProduct(ctx.asarray([2.0, 3.0])))
        op = pickle.loads(pickle.dumps(sc.SparseLinOp(sps.csr_matrix(np.array([[1.0, 2.0], [3.0, 4.0]])), X, X, ctx)))
        op.domain.geometry.weights[0] = 5.0
        x = op.domain.element(ctx.asarray([1.0, 2.0]))
        y = op.codomain.element(ctx.asarray([-1.0, 0.5]))
        assert np.isclose(op.domain.inner(op.apply(x), y), op.domain.inner(x, op.rapply(y)))


# ===========================================================================
# Metric adjoint identity (weighted + general)
# ===========================================================================
class TestMetricAdjoint:
    def test_weighted_metric_adjoint_identity(self, numpy_ctx):
        ctx = numpy_ctx
        domain = sc.DenseCoordinateSpace(
            (2,), ctx, geometry=sc.WeightedInnerProduct(ctx.asarray([2.0, 5.0]))
        )
        codomain = sc.DenseCoordinateSpace(
            (3,), ctx, geometry=sc.WeightedInnerProduct(ctx.asarray([3.0, 7.0, 11.0]))
        )
        dense = np.array([[1.0, -2.0], [0.5, 3.0], [4.0, -1.0]])
        op = sc.SparseLinOp(ctx.assparse(dense), domain, codomain, ctx)
        x = domain.element(ctx.asarray([0.25, -1.5]))
        y = codomain.element(ctx.asarray([2.0, -0.5, 1.25]))

        _assert_adjoint_identity(op, x, y)

    def test_general_metric_adjoint_identity(self, numpy_ctx):
        ctx = numpy_ctx

        class ScalingInnerProduct(sc.InnerProduct):
            def __init__(self, weights):
                self.weights = weights

            def inner(self, ops, x, y):
                return ops.vdot(x, self.weights * y)

            def riesz(self, ops, x):
                return self.weights * x

            def riesz_inverse(self, ops, x):
                return x / self.weights

            @property
            def is_euclidean(self):
                return False

        domain = sc.DenseCoordinateSpace(
            (2,), ctx, geometry=ScalingInnerProduct(ctx.asarray([2.0, 5.0]))
        )
        codomain = sc.DenseCoordinateSpace(
            (3,), ctx, geometry=ScalingInnerProduct(ctx.asarray([3.0, 7.0, 11.0]))
        )
        dense = np.array([[1.0, -2.0], [0.5, 3.0], [4.0, -1.0]])
        op = sc.SparseLinOp(ctx.assparse(dense), domain, codomain, ctx)
        x = domain.element(ctx.asarray([0.25, -1.5]))
        y = codomain.element(ctx.asarray([2.0, -0.5, 1.25]))

        _assert_adjoint_identity(op, x, y)


# ===========================================================================
# Conversion
# ===========================================================================
class TestConvert:
    def test_convert_preserves_action_and_converts_sparse_storage(
        self, numpy_f32_ctx, numpy_ctx
    ):
        src = numpy_f32_ctx
        dst = numpy_ctx
        dom = sc.DenseCoordinateSpace((2,), src)
        cod = sc.DenseCoordinateSpace((3,), src)
        dense = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
        op = sc.SparseLinOp(src.assparse(dense), dom, cod, src)

        op2 = op.convert(dst)
        x = op2.domain.element(op2.ctx.asarray([7.0, 8.0]))

        assert op2 is not op
        assert type(op2.dom) is sc.DenseCoordinateSpace
        assert type(op2.cod) is sc.DenseCoordinateSpace
        assert op2.ops.get_dtype(op2.A) == dst.dtype
        np.testing.assert_allclose(
            to_numpy(op2.apply(x).value), dense.astype(np.float64) @ x.value
        )


# ===========================================================================
# Batched lifting fast paths (checks disabled)
# ===========================================================================
class TestBatchedLifting:
    def test_fast_paths_without_checks(self):
        ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
        dom = sc.DenseCoordinateSpace((2,), ctx, check_level="none")
        cod = sc.DenseCoordinateSpace((3,), ctx, check_level="none")
        sparse = ctx.assparse(sps.csr_matrix([[1.0, 0.0], [0.0, 4.0], [5.0, 6.0]]))
        op = sc.SparseLinOp(sparse, dom, cod, ctx, check_level="none")
        assert op.check_level == "none"
        xs = ctx.asarray([[7.0, 8.0], [1.0, -1.0], [0.5, 2.0]])
        ys = ctx.asarray([[1.0, -1.0, 2.0], [0.0, 3.0, -2.0]])

        np.testing.assert_allclose(to_numpy(op.vapply(dom.stacked(len(xs)).element(xs)).value), (sparse @ np.asarray(xs).T).T)
        np.testing.assert_allclose(to_numpy(op.rvapply(cod.stacked(len(ys)).element(ys)).value), (sparse.T @ np.asarray(ys).T).T)


# ===========================================================================
# JAX jit
# ===========================================================================
@pytest.mark.skipif(not has_jax(), reason="jax is not installed")
class TestJit:
    def test_jit_apply_and_rapply(self):
        import jax

        ctx = sc.Context(sc.JaxOps(), dtype=jax_real_dtype())
        op = sc.SparseLinOp(
            ctx.assparse(
                np.asarray([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=jax_real_dtype())
            ),
            sc.DenseCoordinateSpace((2,), ctx, check_level="none"),
            sc.DenseCoordinateSpace((3,), ctx, check_level="none"),
            ctx,
            check_level="none",
        )
        x = op.domain.element(ctx.asarray([7.0, 8.0]))

        apply_jit = jax.jit(lambda Aop, z: Aop.apply(z))
        rapply_jit = jax.jit(lambda Aop, z: Aop.rapply(z))

        np.testing.assert_allclose(to_numpy(apply_jit(op, x).value), [23.0, 53.0, 83.0])
        np.testing.assert_allclose(
            to_numpy(rapply_jit(op, op.codomain.element(ctx.asarray([1.0, -1.0, 2.0]))).value), [8.0, 10.0]
        )


@pytest.mark.covers("SparseLinOp.is_hermitian")
def test_sparse_hermitian_certificate_distinguishes_transposed_entries(numpy_ctx):
    import scipy.sparse as sparse
    X = sc.DenseVectorSpace((2,), numpy_ctx)
    for matrix, flag in (([[2., 1.], [1., 3.]], True), ([[2., 1.], [0., 3.]], False)):
        op = sc.SparseLinOp(sparse.csr_matrix(matrix), X, X)
        assert op.is_hermitian() is flag


@pytest.mark.regression("torch-sparse-fullgraph")
@pytest.mark.parametrize("layout", ["coo", "csr", "csc", "bsr", "bsc"])
def test_torch_sparse_actions_match_dense_after_value_update(layout):
    torch = pytest.importorskip("torch")
    ctx = sc.Context(sc.TorchOps(), torch.complex128)
    dense = ctx.asarray([[0, 2j, 0, -1], [0, 0, 0, 0]])
    convert = getattr(dense, "to_sparse_" + layout)
    matrix = convert((1, 2)) if layout in ("bsr", "bsc") else convert()
    with sc.use_check_level("none"):
        domain = sc.DenseCoordinateSpace((4,), ctx)
        codomain = sc.DenseCoordinateSpace((2,), ctx)
        op = sc.SparseLinOp(matrix, domain, codomain)
    assert op.to_sparse() is matrix
    x, y = ctx.asarray([1, -2, 3, 4]), ctx.asarray([1j, 3])

    inputs = (domain.element(x), codomain.element(y),
              domain.stacked(2).element(torch.stack((x, -x))),
              codomain.stacked(2).element(torch.stack((y, -y))))

    def actions(x, y, xs, ys):
        return op.apply(x).value, op.rapply(y).value, op.vapply(xs).value, op.rvapply(ys).value

    compiled = torch.compile(actions, fullgraph=True)
    for factor in (1, 2 + 1j):
        matrix.values().mul_(factor)
        dense = dense * factor
        forward, adjoint = dense @ x, dense.mH @ y
        expected = forward, adjoint, torch.stack((forward, -forward)), torch.stack((adjoint, -adjoint))
        torch.testing.assert_close(compiled(*inputs), expected)
        torch.testing.assert_close(actions(*inputs), expected)


@pytest.mark.regression("torch-sparse-fullgraph")
def test_torch_uncoalesced_sparse_values_are_live_and_differentiable():
    torch = pytest.importorskip("torch")
    ctx = sc.Context(sc.TorchOps(), torch.float64)
    indices = torch.tensor([[0, 0, 1], [2, 2, 1]])
    values = ctx.asarray([2, -1, 3]).requires_grad_()
    matrix = torch.sparse_coo_tensor(indices, values, (2, 3))
    with sc.use_check_level("none"):
        op = sc.SparseLinOp(matrix, sc.DenseCoordinateSpace((3,), ctx), sc.DenseCoordinateSpace((2,), ctx))
    x = ctx.asarray([1, -2, 4]).requires_grad_()
    compiled = torch.compile(op.apply, fullgraph=True)
    result = compiled(op.domain.element(x)).value
    torch.testing.assert_close(result, ctx.asarray([4, -6]))
    grad_x, grad_values = torch.autograd.grad(result.sum(), (x, values))
    torch.testing.assert_close(grad_x, ctx.asarray([0, 3, 1]))
    torch.testing.assert_close(grad_values, ctx.asarray([4, 4, -2]))
    with torch.no_grad():
        matrix._values().mul_(2)
    torch.testing.assert_close(compiled(op.domain.element(x)).value, ctx.asarray([8, -12]))



@pytest.mark.regression("torch-block-sparse-stale-values")
@pytest.mark.regression("torch-operator-repeated-backward")
@pytest.mark.parametrize("layout", ["coo", "csr", "csc", "bsr", "bsc"])
def test_torch_sparse_leaf_survives_independent_backwards_and_updates(layout):
    torch = pytest.importorskip("torch")
    ctx = sc.Context(sc.TorchOps(), torch.float64)
    dense = ctx.asarray([[1, 2], [3, 4]])
    if layout in ("bsr", "bsc"):
        # Transposing the blocks makes their values noncontiguous.
        matrix = getattr(dense.T, "to_sparse_" + layout)((2, 2)).transpose(0, 1)
    else:
        matrix = getattr(dense, "to_sparse_" + layout)()
    matrix.requires_grad_()
    with sc.use_check_level("none"):
        space = sc.DenseCoordinateSpace((2,), ctx)
        op = sc.SparseLinOp(matrix, space, space)

    def actions(x, y):
        return op.apply(x).value, op.rapply(y).value

    compiled = torch.compile(actions, fullgraph=True)
    x, y = ctx.asarray([1, 2]), ctx.asarray([-3, 4])
    for step in range(2):
        if step:
            with torch.no_grad():
                matrix.values().mul_(2)
        reference = matrix.detach().to_dense()
        for evaluate in (actions, compiled):
            forward, adjoint = evaluate(space.element(x), space.element(y))
            torch.testing.assert_close(forward, reference @ x)
            torch.testing.assert_close(adjoint, reference.T @ y)
            grad, = torch.autograd.grad(forward.sum() + adjoint.sum(), matrix)
            torch.testing.assert_close(grad.to_dense(), x[None, :] + y[:, None])


@pytest.mark.regression("torch-sparse-fullgraph")
def test_sparse_hermiticity_after_value_update():
    torch = pytest.importorskip("torch")
    ctx = sc.Context(sc.TorchOps(), torch.complex128)
    space = sc.DenseCoordinateSpace((2,), ctx)
    matrix = ctx.asarray([[1, 2j], [-2j, 1]]).to_sparse_coo()
    op = sc.SparseLinOp(matrix, space, space)
    assert op.is_hermitian()
    matrix.values().mul_(2)
    assert op.is_hermitian()
    matrix.values().mul_(1j)
    assert not op.is_hermitian()


@pytest.mark.regression("torch-sparse-fullgraph")
def test_compiled_sparse_solve_uses_independent_loop_inputs():
    torch = pytest.importorskip("torch")
    ctx = sc.Context(sc.TorchOps(), torch.float64)
    with sc.use_check_level("none"):
        space = sc.DenseCoordinateSpace((3,), ctx)
        dense = ctx.asarray([[3, 1, 0], [1, 4, 0], [0, 0, 2]])
        op = sc.SparseLinOp(dense.to_sparse_coo(), space, space)
    rhs = ctx.asarray([2, 1, 3])
    solve = torch.compile(lambda b: sc.cg(op, b, tol=1e-9, maxiter=10).x, fullgraph=True)
    torch.testing.assert_close(solve(space.element(rhs)).value, torch.linalg.solve(dense, rhs))
