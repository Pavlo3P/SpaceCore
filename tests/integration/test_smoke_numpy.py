import importlib

import numpy as np

from tests._helpers import to_numpy


def test_smoke_numpy_workflow():
    sc = importlib.import_module("spacecore")
    ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
    x_space = sc.DenseCoordinateSpace((2,), ctx)
    y_space = sc.DenseCoordinateSpace((3,), ctx)
    op = sc.DenseLinOp(ctx.asarray([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), x_space, y_space, ctx)

    x = x_space.element(ctx.asarray([7.0, 8.0]))
    y = op.apply(x)

    assert y.space == y_space
    assert np.allclose(to_numpy(y.value), [23.0, 53.0, 83.0])
    product = sc.TreeSpace.from_leaf_spaces((x_space, y_space), ctx)
    pair = product.element((x.value, y.value))
    roundtrip = product.unflatten(product.flatten(pair))
    assert roundtrip.space == product
    assert np.allclose(to_numpy(roundtrip.value[0]), to_numpy(x.value))
    assert np.allclose(to_numpy(roundtrip.value[1]), to_numpy(y.value))
