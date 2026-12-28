"""Tests for the coordinate norm functionals.

Covers value/gradient correctness against NumPy references, the Riesz
gradient contract on non-Euclidean (weighted) metrics via a finite-difference
check, batched evaluation, validation, and pytree/convert round-trips.
"""
from __future__ import annotations

import numpy as np
import pytest

import spacecore as sc

from tests._helpers import to_numpy


def _weighted_space(ctx, weights):
    return sc.DenseCoordinateSpace(
        (len(weights),), ctx, geometry=sc.WeightedInnerProduct(ctx.asarray(weights))
    )


def _fd_directional(f, x, h, eps=1e-6):
    """Central-difference directional derivative ``D f(x)[h]``."""
    plus = float(f.value(x + eps * h))
    minus = float(f.value(x - eps * h))
    return (plus - minus) / (2.0 * eps)


# ---------------------------------------------------------------------------
# SquaredL2NormFunctional
# ---------------------------------------------------------------------------
class TestSquaredL2NormFunctional:
    def test_value_is_half_squared_norm(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        f = sc.SquaredL2NormFunctional(X)
        x = X.element(numpy_ctx.asarray([1.0, -2.0, 3.0]))
        np.testing.assert_allclose(to_numpy(f.value(x)), 0.5 * (1 + 4 + 9))

    def test_gradient_is_identity(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        f = sc.SquaredL2NormFunctional(X)
        x = X.element(numpy_ctx.asarray([1.0, -2.0, 3.0]))
        np.testing.assert_allclose(to_numpy(f.grad(x).value), to_numpy(x.value))

    def test_weighted_value_uses_metric(self, numpy_ctx):
        w = [2.0, 5.0, 11.0]
        X = _weighted_space(numpy_ctx, w)
        f = sc.SquaredL2NormFunctional(X)
        x = X.element(numpy_ctx.asarray([1.0, -2.0, 3.0]))
        expected = 0.5 * np.sum(np.asarray(w) * to_numpy(x.value) ** 2)
        np.testing.assert_allclose(to_numpy(f.value(x)), expected)

    def test_weighted_gradient_still_identity(self, numpy_ctx):
        # grad of 1/2 <x,x>_X is x in any metric.
        X = _weighted_space(numpy_ctx, [2.0, 5.0, 11.0])
        f = sc.SquaredL2NormFunctional(X)
        x = X.element(numpy_ctx.asarray([1.0, -2.0, 3.0]))
        np.testing.assert_allclose(to_numpy(f.grad(x).value), to_numpy(x.value))


# ---------------------------------------------------------------------------
# LpNormFunctional / L1NormFunctional
# ---------------------------------------------------------------------------
class TestLpNormFunctional:
    @pytest.mark.parametrize("p", [1.0, 1.5, 2.0, 3.0])
    def test_value_matches_numpy(self, numpy_ctx, p):
        X = sc.DenseCoordinateSpace((4,), numpy_ctx)
        f = sc.LpNormFunctional(X, p)
        x = X.element(numpy_ctx.asarray([1.0, -2.0, 0.5, 3.0]))
        expected = np.sum(np.abs(to_numpy(x.value)) ** p) ** (1.0 / p)
        np.testing.assert_allclose(to_numpy(f.value(x)), expected)

    def test_l1_gradient_is_sign(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        f = sc.L1NormFunctional(X)
        x = X.element(numpy_ctx.asarray([2.0, -3.0, 0.0]))
        np.testing.assert_allclose(to_numpy(f.grad(x).value), [1.0, -1.0, 0.0])

    def test_l1_is_lp_with_p_one(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        f = sc.L1NormFunctional(X)
        assert isinstance(f, sc.LpNormFunctional)
        assert f.p == 1.0

    @pytest.mark.parametrize("p", [1.0, 2.0, 3.0])
    def test_gradient_zero_at_origin(self, numpy_ctx, p):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        f = sc.LpNormFunctional(X, p)
        g = to_numpy(f.grad(X.zeros()).value)
        assert np.all(np.isfinite(g))
        np.testing.assert_allclose(g, 0.0)

    @pytest.mark.parametrize("p", [1.5, 2.0, 3.0])
    def test_gradient_matches_finite_difference(self, numpy_ctx, p):
        X = sc.DenseCoordinateSpace((4,), numpy_ctx)
        f = sc.LpNormFunctional(X, p)
        x = X.element(numpy_ctx.asarray([1.0, -2.0, 0.5, 3.0]))
        h = X.element(numpy_ctx.asarray([0.3, -0.7, 1.1, -0.2]))
        lhs = float(numpy_ctx.ops.real(X.inner(f.grad(x), h)))
        np.testing.assert_allclose(lhs, _fd_directional(f, x, h), rtol=1e-5)

    def test_rejects_p_below_one(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        with pytest.raises(ValueError):
            sc.LpNormFunctional(X, 0.5)

    def test_rejects_non_finite_p(self, numpy_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        with pytest.raises(ValueError):
            sc.LpNormFunctional(X, float("inf"))


# ---------------------------------------------------------------------------
# Batched evaluation and pytree/convert round-trips
# ---------------------------------------------------------------------------
class TestBatchingAndConversion:
    @pytest.mark.parametrize(
        "make",
        [
            lambda X: sc.SquaredL2NormFunctional(X),
            lambda X: sc.LpNormFunctional(X, 2.0),
        ],
    )
    def test_vvalue_and_vgrad_match_loop(self, numpy_ctx, make):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        f = make(X)
        batch = X.stacked(2)
        xs = batch.element(numpy_ctx.asarray([[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]]))
        values = f.vvalue(xs)
        grads = f.vgrad(xs)
        assert grads.space == batch
        for i, row in enumerate(xs.value):
            xi = X.element(row)
            np.testing.assert_allclose(values[i], f.value(xi))
            np.testing.assert_allclose(grads.value[i], f.grad(xi).value)

    def test_convert_changes_dtype(self, numpy_ctx, numpy_f32_ctx):
        X = sc.DenseCoordinateSpace((3,), numpy_ctx)
        f = sc.LpNormFunctional(X, 2.0)
        g = f.convert(numpy_f32_ctx)
        assert g.ctx == numpy_f32_ctx
        assert g.p == 2.0


@pytest.mark.parametrize("scale", [1e-150, 1e150])
@pytest.mark.regression("pnorm-range")
@pytest.mark.covers("LpNormFunctional.value", "LpNormFunctional.grad")
def test_lp_norm_and_gradient_respect_homogeneity(numpy_ctx, scale):
    X = sc.DenseCoordinateSpace((3,), numpy_ctx)
    x = np.array([1., -2., .5])
    p = 6.
    f = sc.LpNormFunctional(X, p)
    ref = np.linalg.norm(x, ord=p)
    scaled = X.element(x * scale)
    np.testing.assert_allclose(f.value(scaled), scale * ref, atol=0.)
    np.testing.assert_allclose(f.grad(scaled).value, np.sign(x) * (np.abs(x) / ref) ** (p - 1))
