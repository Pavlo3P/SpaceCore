"""A weighted pullback gradient and L1 proximal step in a single compiled function."""
import numpy as np
import pytest

import spacecore as sc


@pytest.fixture(params=["none", "cheap"])
def trace_cap(request):
    previous = sc.get_traced_check_level()
    sc.set_traced_check_level(request.param)
    yield
    sc.set_traced_check_level(previous)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_compiled_step_matches_weighted_coordinate_formula(backend, trace_cap):
    if backend == "jax":
        jax = pytest.importorskip("jax")
        ctx = sc.Context(sc.JaxOps(), np.float32)
        compile_step = jax.jit
    else:
        torch = pytest.importorskip("torch")
        ctx = sc.Context(sc.TorchOps(), torch.float32)

        def compile_step(fn):
            return torch.compile(fn, fullgraph=True)

    M = np.array([[1., 2., -1.], [3., -.5, 1.]], dtype=np.float32)
    wx = np.array([2., 1., 4.], dtype=np.float32)
    wy = np.array([3., .5], dtype=np.float32)
    X = sc.DenseCoordinateSpace((3,), ctx, geometry=sc.WeightedInnerProduct(ctx.asarray(wx)))
    Y = sc.DenseCoordinateSpace((2,), ctx, geometry=sc.WeightedInnerProduct(ctx.asarray(wy)))
    A = sc.DenseLinOp(ctx.asarray(M), X, Y)
    smooth = sc.SquaredL2NormFunctional(Y) @ A
    penalty = .7 * sc.L1NormFunctional(X)

    @compile_step
    def update(x, step):
        value, gradient = smooth.value_and_grad(x)
        return value, gradient, penalty.prox(X.axpy(-step, gradient, x), step)

    x = np.array([.2, -1., .03], dtype=np.float32)
    expected_gradient = (M.T @ (wy * (M @ x))) / wx
    start = X.element(ctx.asarray(x))
    for step in (.05, .3):
        value, gradient, iterate = update(start, ctx.asarray(step))
        assert gradient.space == iterate.space == X
        np.testing.assert_allclose(np.asarray(value), .5 * np.sum(wy * (M @ x) ** 2), rtol=2e-6)
        v = x - step * expected_gradient
        expected = np.sign(v) * np.maximum(np.abs(v) - step * .7 / wx, 0.)
        np.testing.assert_allclose(np.asarray(gradient.value), expected_gradient, rtol=2e-6)
        np.testing.assert_allclose(np.asarray(iterate.value), expected, atol=2e-6)
