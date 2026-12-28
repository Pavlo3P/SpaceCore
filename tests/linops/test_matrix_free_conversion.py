"""A matrix-free adjoint uses the geometry of the operator's own endpoints, also after a rebuild."""
import warnings

import numpy as np
import optree
import pytest

import spacecore as sc


def _weighted_swap():
    ctx = sc.Context(sc.NumpyOps(), np.float64)
    X = sc.DenseCoordinateSpace((2,), ctx, geometry=sc.WeightedInnerProduct(ctx.asarray([1., 4.])))
    # A swap: its coordinate adjoint is itself, its weighted adjoint is not.
    return sc.MatrixFreeLinOp(lambda x: x[[1, 0]], lambda y: y[[1, 0]], X, X, ctx, euclidean_adjoint=True)


def _pytree_round_trip(A):
    leaves, spec = optree.tree_flatten(A, namespace="spacecore")
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a rebuild is not a new construction: no advisory
        return optree.tree_unflatten(spec, leaves)


@pytest.mark.parametrize("rebuild", [lambda A: A, _pytree_round_trip], ids=["direct", "pytree"])
def test_coordinate_adjoint_follows_the_converted_spaces(rebuild):
    torch = pytest.importorskip("torch")
    B = rebuild(_weighted_swap()).convert(sc.Context(sc.TorchOps(), torch.float64))
    Y = B.domain
    x = Y.element(torch.tensor([1., -2.], dtype=torch.float64))
    y = Y.element(torch.tensor([.5, 3.], dtype=torch.float64))

    assert float(Y.inner(B.apply(x), y)) == pytest.approx(float(Y.inner(x, B.rapply(y))))
