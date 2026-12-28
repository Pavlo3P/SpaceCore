"""Tests for the InnerProduct hierarchy.

Checklist items 4, 5, 6:

* :class:`spacecore.InnerProduct` — abstract ``inner`` / ``riesz`` /
  ``riesz_inverse`` / ``validate_for`` / ``is_euclidean``.
* :class:`spacecore.EuclideanInnerProduct` — ``inner = vdot.real`` for real,
  conj-bilinear for complex; ``riesz``/``riesz_inverse`` are identity.
* :class:`spacecore.WeightedInnerProduct` — symmetry, positivity, riesz
  round-trip, conversion, validation of weight shape / sign / finiteness.

Gap-fill (per audit):

* ``WeightedInnerProduct.validate_for`` rejects negative weights, zero
  weights, non-finite weights, wrong-shape weights, complex weights for a
  real-valued context.
* ``riesz ∘ riesz_inverse = id`` round-trip on weighted geometry.
* Explicit conjugate symmetry of ``inner`` on a complex sample.
"""
from __future__ import annotations

import numpy as np
import pytest

import spacecore as sc
from tests.generators._protocol import GeneratedCase

from tests._helpers import to_numpy


# ===========================================================================
# InnerProduct: abstract surface
# ===========================================================================
class TestInnerProductAbstract:
    def test_abstract_methods_exist(self):
        for name in ("inner", "riesz", "riesz_inverse", "validate_for"):
            assert hasattr(sc.InnerProduct, name)

    def test_is_euclidean_is_a_property(self):
        assert isinstance(
            sc.InnerProduct.is_euclidean, (property, type(sc.InnerProduct.is_euclidean))
        )


# ===========================================================================
# EuclideanInnerProduct
# ===========================================================================
class TestEuclideanInnerProduct:
    def test_is_euclidean_true(self):
        assert sc.EuclideanInnerProduct().is_euclidean is True

    def test_inner_matches_vdot_on_real(self, numpy_ctx):
        space = sc.DenseCoordinateSpace((3,), numpy_ctx)
        x = space.element(numpy_ctx.asarray([1.0, 2.0, 3.0]))
        y = space.element(numpy_ctx.asarray([4.0, 5.0, 6.0]))
        np.testing.assert_allclose(space.inner(x, y), np.vdot(to_numpy(x.value), to_numpy(y.value)))

    def test_inner_is_conj_bilinear_on_complex(self, numpy_complex_ctx):
        """``<αx, y> = conj(α)·<x, y>`` for the Euclidean inner product."""
        space = sc.DenseCoordinateSpace((3,), numpy_complex_ctx)
        x = space.element(numpy_complex_ctx.asarray([1 + 2j, -3 + 1j, 0.5 + 0.25j]))
        y = space.element(numpy_complex_ctx.asarray([2 - 1j, 4 + 0j, 1 - 0.5j]))
        alpha = 2.0 - 3.0j
        lhs = space.inner(alpha * x, y)
        rhs = np.conj(alpha) * space.inner(x, y)
        np.testing.assert_allclose(to_numpy(lhs), to_numpy(rhs))

    def test_riesz_is_identity_for_real(self, numpy_ctx):
        space = sc.DenseCoordinateSpace((3,), numpy_ctx)
        x = numpy_ctx.asarray([1.0, 2.0, 3.0])
        assert space.riesz(space.element(x)) is x

    def test_riesz_inverse_is_identity_for_real(self, numpy_ctx):
        space = sc.DenseCoordinateSpace((3,), numpy_ctx)
        x = numpy_ctx.asarray([1.0, 2.0, 3.0])
        assert space.riesz_inverse(x).value is x


# ===========================================================================
# WeightedInnerProduct: validation and round-trip
# ===========================================================================
class TestWeightedInnerProduct:
    def test_is_euclidean_false(self, numpy_ctx):
        geom = sc.WeightedInnerProduct(numpy_ctx.asarray([2.0, 3.0]))
        assert geom.is_euclidean is False

    def test_inner_uses_weights(self, numpy_ctx):
        geom = sc.WeightedInnerProduct(numpy_ctx.asarray([2.0, 3.0]))
        space = sc.DenseCoordinateSpace((2,), numpy_ctx, geometry=geom)
        x = space.element(numpy_ctx.asarray([1.0, 4.0]))
        y = space.element(numpy_ctx.asarray([5.0, 6.0]))
        # <x, w·y>: 1*2*5 + 4*3*6 = 10 + 72 = 82
        np.testing.assert_allclose(space.inner(x, y), 82.0)

    def test_riesz_multiplies_by_weights(self, numpy_ctx):
        geom = sc.WeightedInnerProduct(numpy_ctx.asarray([2.0, 3.0]))
        space = sc.DenseCoordinateSpace((2,), numpy_ctx, geometry=geom)
        x = numpy_ctx.asarray([1.0, 4.0])
        np.testing.assert_allclose(space.riesz(space.element(x)), [2.0, 12.0])

    def test_riesz_round_trip(self, numpy_ctx):
        """``riesz_inverse(riesz(x)) == x``."""
        geom = sc.WeightedInnerProduct(numpy_ctx.asarray([2.0, 3.0]))
        space = sc.DenseCoordinateSpace((2,), numpy_ctx, geometry=geom)
        x = numpy_ctx.asarray([1.0, 4.0])
        np.testing.assert_allclose(space.riesz_inverse(space.riesz(space.element(x))).value, x)
        np.testing.assert_allclose(space.riesz(space.riesz_inverse(x)), x)

    def test_inner_is_symmetric_on_real(self, numpy_ctx):
        geom = sc.WeightedInnerProduct(numpy_ctx.asarray([2.0, 3.0]))
        space = sc.DenseCoordinateSpace((2,), numpy_ctx, geometry=geom)
        x = space.element(numpy_ctx.asarray([1.0, 4.0]))
        y = space.element(numpy_ctx.asarray([5.0, 6.0]))
        np.testing.assert_allclose(space.inner(x, y), space.inner(y, x))


# ===========================================================================
# WeightedInnerProduct.validate_for: rejects ill-formed weights
# ===========================================================================
class TestWeightedValidation:
    @pytest.mark.parametrize("weights, expected_match", [
        ([1.0, -1.0], "strictly positive"),
        ([1.0, 0.0], "strictly positive"),
        ([1.0, float("inf")], "finite"),
        ([1.0, float("nan")], "finite"),
        ([[1.0, 2.0]], "coordinate shape"),
        ([1.0, 2.0, 3.0], "coordinate shape"),
    ])
    def test_rejects_invalid_weights_on_real_ctx(self, numpy_ctx, weights, expected_match):
        weights_arr = numpy_ctx.asarray(np.asarray(weights, dtype=np.float64))
        with pytest.raises((TypeError, ValueError), match=expected_match):
            sc.DenseCoordinateSpace((2,), numpy_ctx, geometry=sc.WeightedInnerProduct(weights_arr))

    def test_rejects_complex_weights_on_real_ctx(self, numpy_complex_ctx):
        weights = numpy_complex_ctx.asarray([1.0 + 1.0j, 2.0 + 0.0j])
        with pytest.raises((TypeError, ValueError), match="real-valued"):
            sc.DenseCoordinateSpace((2,), numpy_complex_ctx,
                                    geometry=sc.WeightedInnerProduct(weights))

    def test_rejects_weights_with_wrong_context_dtype(self, numpy_ctx, numpy_complex_ctx):
        """Weight dtype must match context dtype."""
        weights = numpy_ctx.asarray([1.0, 2.0])  # float64
        with pytest.raises(TypeError, match="context dtype"):
            sc.DenseCoordinateSpace(
                (2,), numpy_complex_ctx,
                geometry=sc.WeightedInnerProduct(weights),
            )


# ===========================================================================
# WeightedInnerProduct: conversion across contexts
# ===========================================================================
class TestWeightedConversion:
    def test_convert_recasts_weights(self, numpy_ctx, numpy_f32_ctx):
        geom = sc.WeightedInnerProduct(numpy_ctx.asarray([2.0, 3.0]))
        converted = geom.convert(numpy_f32_ctx)
        assert isinstance(converted, sc.WeightedInnerProduct)
        # Compare via dtype on the converted weights — they should
        # honor the new context's dtype.
        assert converted.weights.dtype == numpy_f32_ctx.dtype

    def test_convert_preserves_weight_values(self, numpy_ctx, numpy_f32_ctx):
        geom = sc.WeightedInnerProduct(numpy_ctx.asarray([2.0, 3.0]))
        converted = geom.convert(numpy_f32_ctx)
        np.testing.assert_allclose(to_numpy(converted.weights), [2.0, 3.0])


@pytest.mark.regression("complex-metric-weights")
@pytest.mark.covers("WeightedInnerProduct.validate_for")
def test_small_imaginary_weight_is_rejected(numpy_complex_ctx):
    weights = numpy_complex_ctx.asarray([1e-10 + 1e-9j])
    with pytest.raises(ValueError, match="real"):
        sc.DenseCoordinateSpace((1,), numpy_complex_ctx, geometry=sc.WeightedInnerProduct(weights))


@pytest.mark.regression("torch-metric-autograd")
@pytest.mark.covers("WeightedInnerProduct.__eq__", "WeightedInnerProduct.inner")
def test_positive_torch_weights_remain_differentiable():
    torch = pytest.importorskip("torch")
    ctx = sc.Context(sc.TorchOps(), torch.float64)
    weights = torch.tensor([2.], dtype=torch.float64, requires_grad=True)
    geometry = sc.WeightedInnerProduct(weights)
    assert geometry == geometry
    X = sc.DenseCoordinateSpace((1,), ctx, geometry=geometry)
    v = X.element(ctx.asarray([3.]))
    value = X.inner(v, v)
    torch.testing.assert_close(value, ctx.asarray(18.))
    value.backward()
    torch.testing.assert_close(weights.grad, ctx.asarray([9.]))


def _geometry_cases():
    ctx = sc.Context(sc.NumpyOps(), np.float64)
    coords = sc.DenseCoordinateSpace((2,), ctx)
    weights = np.array([2., 3.])
    M = np.array([[2., .5], [.5, 1.]])
    return [
        GeneratedCase(geo, {"M": matrix, "space": coords}, id=type(geo).__name__)
        for geo, matrix in (
            (sc.EuclideanInnerProduct(), np.eye(2)),
            (sc.WeightedInnerProduct(weights), np.diag(weights)),
            (sc.OperatorInnerProduct(sc.DenseLinOp(M, coords, coords),
                                     sc.DenseLinOp(np.linalg.inv(M), coords, coords)), M),
        )
    ]


@pytest.mark.parametrize("case", _geometry_cases(), ids=lambda case: case.id)
@pytest.mark.covers("InnerProduct", "InnerProduct.inner", "InnerProduct.riesz", "InnerProduct.riesz_inverse",
                   "InnerProduct.has_riesz_maps", "InnerProduct.convert", "InnerProduct.validate_for")
def test_geometry_representation_agrees_with_its_gram_matrix(case):
    geo, M, space = case.obj, case.reference["M"], case.reference["space"]
    x, y = np.array([.5, 1.]), np.array([2., -1.])
    assert geo.validate_for(space) is None and geo.has_riesz_maps
    assert geo == geo and geo != object()
    np.testing.assert_allclose(geo.inner(space.ops, x, y), x @ M @ y)
    np.testing.assert_allclose(geo.riesz(space.ops, x), M @ x)
    np.testing.assert_allclose(geo.riesz_inverse(space.ops, y), np.linalg.solve(M, y))
    ctx = sc.Context(sc.NumpyOps(), np.float32)
    converted = geo.convert(ctx)
    assert converted.validate_for(space.convert(ctx)) is None
    result = converted.riesz(ctx.ops, ctx.asarray(x))
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, M @ x, rtol=1e-6)


@pytest.mark.covers("EuclideanInnerProduct.__eq__", "OperatorInnerProduct.__eq__", "StackedSpace.geometry",
                   "HermitianSpace.is_hermitian", "RealField.ones")
def test_metric_identity_and_space_specific_members(numpy_ctx):
    X = sc.DenseCoordinateSpace((2,), numpy_ctx)
    identity = sc.IdentityLinOp(X)
    metric = sc.OperatorInnerProduct(identity, identity)
    assert metric == sc.OperatorInnerProduct(identity, identity) and metric != sc.OperatorInnerProduct(identity)
    assert X.geometry == sc.EuclideanInnerProduct() and X.geometry != metric
    weights = sc.WeightedInnerProduct(numpy_ctx.asarray([2., 4.]))
    stack = sc.DenseCoordinateSpace((2,), numpy_ctx, geometry=weights).stacked(3)
    assert stack.geometry == weights
    H = sc.HermitianSpace(2, ctx=numpy_ctx)
    assert H.is_hermitian(numpy_ctx.asarray([[1., 2.], [2., 3.]]))
    assert not H.is_hermitian(numpy_ctx.asarray([[1., 2.], [0., 3.]]))
    one = sc.RealField(numpy_ctx).ones()
    assert one.shape == () and one.dtype == numpy_ctx.dtype and one == 1
