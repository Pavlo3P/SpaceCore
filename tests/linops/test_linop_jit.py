"""JAX ``jit`` compatibility tests for the LinOp / space layer.

Checklist section 6 (JAX jit):

* ``DenseLinOp.apply`` / ``rapply`` compile under ``jax.jit`` when the operator
  is passed as a traced argument.
* Decorated ``apply`` / ``rapply`` and ``LinOpQuadraticForm.value`` / ``grad``
  compile under ``jax.jit``.
* Tensor-shaped ``DenseLinOp`` preserves codomain shape under ``jit``.
* Product linops (one-column and one-row ``BlockMatrixLinOp`` /
  ``BlockDiagonalLinOp``) compile ``apply`` / ``rapply`` under ``jit``.
* ``SparseLinOp.apply`` / ``rapply`` compile under ``jit``.
* ``TreeSpace.flatten`` / ``unflatten`` round-trip under ``jit``.

The whole module is skipped when JAX is not installed.
"""
from __future__ import annotations

import numpy as np
import pytest

import spacecore as sc

from tests._helpers import has_jax, jax_real_dtype, to_numpy


pytestmark = pytest.mark.skipif(not has_jax(), reason="jax is not installed")


@pytest.fixture(autouse=True)
def _unchecked_objects():
    """Every object built in this module carries ``check_level="none"``."""
    with sc.use_check_level("none"):
        yield


def _jax_ctx():
    return sc.Context(sc.JaxOps(), dtype=jax_real_dtype())


# ===========================================================================
# DenseLinOp under jit
# ===========================================================================
class TestDenseLinOpJit:
    def test_apply_and_rapply_with_operator_argument(self):
        jax = pytest.importorskip("jax")

        ctx = _jax_ctx()
        op = sc.DenseLinOp(
            ctx.asarray([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
            sc.DenseCoordinateSpace((2,), ctx),
            sc.DenseCoordinateSpace((3,), ctx),
            ctx,
        )
        x = op.domain.element(ctx.asarray([7.0, 8.0]))
        y = op.codomain.element(ctx.asarray([1.0, -1.0, 2.0]))

        apply_jit = jax.jit(lambda A, z: A.apply(z))
        rapply_jit = jax.jit(lambda A, z: A.rapply(z))

        np.testing.assert_allclose(to_numpy(apply_jit(op, x).value), [23.0, 53.0, 83.0])
        np.testing.assert_allclose(to_numpy(rapply_jit(op, y).value), [8.0, 10.0])

    def test_decorated_apply_rapply_value_and_grad_jit_compile(self):
        jax = pytest.importorskip("jax")

        ctx = _jax_ctx()
        space = sc.DenseCoordinateSpace((2,), ctx)
        op = sc.DenseLinOp(ctx.asarray([[2.0, 1.0], [1.0, 4.0]]), space, space, ctx)
        q = sc.LinOpQuadraticForm(op, ctx=ctx)
        x = op.domain.element(ctx.asarray([3.0, -1.0]))

        apply_jit = jax.jit(lambda A, z: A.apply(z))
        rapply_jit = jax.jit(lambda A, z: A.rapply(z))
        value_jit = jax.jit(lambda functional, z: functional.value(z))
        grad_jit = jax.jit(lambda functional, z: functional.grad(z))

        np.testing.assert_allclose(to_numpy(apply_jit(op, x).value), to_numpy(op.apply(x).value))
        np.testing.assert_allclose(to_numpy(rapply_jit(op, x).value), to_numpy(op.rapply(x).value))
        np.testing.assert_allclose(to_numpy(value_jit(q, x)), to_numpy(q.value(x)))
        np.testing.assert_allclose(to_numpy(grad_jit(q, x).value), to_numpy(q.grad(x).value))

    def test_tensor_dense_linop_jit_preserves_shapes(self):
        jax = pytest.importorskip("jax")

        ctx = _jax_ctx()
        dom = sc.DenseCoordinateSpace((2, 2), ctx)
        cod = sc.DenseCoordinateSpace((3, 1), ctx)
        A = ctx.asarray(np.arange(12, dtype=np.float32).reshape(cod.shape + dom.shape))
        op = sc.DenseLinOp(A, dom, cod, ctx)
        x = op.domain.element(ctx.asarray([[1.0, 2.0], [3.0, 4.0]]))

        apply_jit = jax.jit(lambda Aop, z: Aop.apply(z))
        y = apply_jit(op, x)

        assert y.space == cod
        assert y.value.shape == cod.shape
        np.testing.assert_allclose(to_numpy(y.value), to_numpy(op.apply(x).value))


# ===========================================================================
# SparseLinOp under jit
# ===========================================================================
class TestSparseLinOpJit:
    def test_sparse_linop_jit_apply_if_supported(self):
        jax = pytest.importorskip("jax")

        ctx = _jax_ctx()
        op = sc.SparseLinOp(
            ctx.assparse(
                np.asarray([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=jax_real_dtype())
            ),
            sc.DenseCoordinateSpace((2,), ctx),
            sc.DenseCoordinateSpace((3,), ctx),
            ctx,
        )
        x = op.domain.element(ctx.asarray([7.0, 8.0]))

        apply_jit = jax.jit(lambda Aop, z: Aop.apply(z))
        rapply_jit = jax.jit(lambda Aop, z: Aop.rapply(z))

        np.testing.assert_allclose(to_numpy(apply_jit(op, x).value), [23.0, 53.0, 83.0])
        np.testing.assert_allclose(
            to_numpy(rapply_jit(op, op.codomain.element(ctx.asarray([1.0, -1.0, 2.0]))).value), [8.0, 10.0]
        )


# ===========================================================================
# Product linops under jit
# ===========================================================================
class TestProductLinOpsJit:
    def test_product_linops_jit_compile(self):
        jax = pytest.importorskip("jax")

        ctx = _jax_ctx()
        X = sc.DenseCoordinateSpace((2,), ctx)
        Y1 = sc.DenseCoordinateSpace((2,), ctx)
        Y2 = sc.DenseCoordinateSpace((1,), ctx)
        A1 = sc.DenseLinOp(ctx.asarray([[1.0, 2.0], [3.0, 4.0]]), X, Y1, ctx)
        A2 = sc.DenseLinOp(ctx.asarray([[5.0, 6.0]]), X, Y2, ctx)
        stacked = sc.BlockMatrixLinOp.stack((A1, A2))
        x = X.element(ctx.asarray([7.0, 8.0]))

        stacked_apply = jax.jit(lambda Aop, z: Aop.apply(z))
        stacked_rapply = jax.jit(lambda Aop, z: Aop.rapply(z))
        y = stacked_apply(stacked, x)
        ys = (ctx.asarray([1.0, -1.0]), ctx.asarray([2.0]))
        xr = stacked_rapply(stacked, stacked.codomain.element(ys))

        np.testing.assert_allclose(to_numpy(y.value[0]), [23.0, 53.0])
        np.testing.assert_allclose(to_numpy(y.value[1]), [83.0])
        np.testing.assert_allclose(to_numpy(xr.value), [8.0, 10.0])

        X1 = sc.DenseCoordinateSpace((2,), ctx)
        X2 = sc.DenseCoordinateSpace((3,), ctx)
        Z1 = sc.DenseCoordinateSpace((2,), ctx)
        Z2 = sc.DenseCoordinateSpace((1,), ctx)
        B1 = sc.DenseLinOp(ctx.asarray([[1.0, 2.0], [3.0, 4.0]]), X1, Z1, ctx)
        B2 = sc.DenseLinOp(ctx.asarray([[5.0, 6.0, 7.0]]), X2, Z2, ctx)
        block = sc.BlockDiagonalLinOp.from_operators((B1, B2))
        x1 = ctx.asarray([7.0, 8.0])
        x2 = ctx.asarray([1.0, 2.0, 3.0])

        block_apply = jax.jit(lambda Aop, z: Aop.apply(z))
        block_rapply = jax.jit(lambda Aop, z: Aop.rapply(z))
        z = block_apply(block, block.domain.element((x1, x2)))
        zr = block_rapply(block, block.codomain.element(ys))

        np.testing.assert_allclose(to_numpy(z.value[0]), [23.0, 53.0])
        np.testing.assert_allclose(to_numpy(z.value[1]), [38.0])
        np.testing.assert_allclose(to_numpy(zr.value[0]), [-2.0, -2.0])
        np.testing.assert_allclose(to_numpy(zr.value[1]), [10.0, 12.0, 14.0])

        sum_to_single = sc.BlockMatrixLinOp.from_operators((A1, A1))
        sum_apply = jax.jit(lambda Aop, z: Aop.apply(z))
        sum_rapply = jax.jit(lambda Aop, z: Aop.rapply(z))

        np.testing.assert_allclose(
            to_numpy(sum_apply(sum_to_single, sum_to_single.domain.element((x.value, x.value))).value), [46.0, 106.0]
        )
        yr = sum_rapply(sum_to_single, sum_to_single.codomain.element(ys[0]))
        np.testing.assert_allclose(to_numpy(yr.value[0]), [-2.0, -2.0])
        np.testing.assert_allclose(to_numpy(yr.value[1]), [-2.0, -2.0])


# ===========================================================================
# Product-space flatten / unflatten under jit
# ===========================================================================
class TestProductSpaceJit:
    def test_product_space_flatten_unflatten_jit_compile(self):
        jax = pytest.importorskip("jax")

        ctx = _jax_ctx()
        X1 = sc.DenseCoordinateSpace((2, 2), ctx)
        X2 = sc.DenseCoordinateSpace((3,), ctx)
        product = sc.TreeSpace.from_leaf_spaces((X1, X2), ctx)
        x1 = ctx.asarray([[1.0, 2.0], [3.0, 4.0]])
        x2 = ctx.asarray([5.0, 6.0, 7.0])

        flatten_jit = jax.jit(product.flatten)
        unflatten_jit = jax.jit(lambda v: product.unflatten(v))

        flat = flatten_jit(product.element((x1, x2)))
        roundtrip = unflatten_jit(flat)

        np.testing.assert_allclose(
            to_numpy(flat), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        )
        np.testing.assert_allclose(to_numpy(roundtrip.value[0]), to_numpy(x1))
        np.testing.assert_allclose(to_numpy(roundtrip.value[1]), to_numpy(x2))
