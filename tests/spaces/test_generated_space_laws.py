from __future__ import annotations

import numpy as np
import optree
import pytest

import spacecore as sc

from tests.generators import jordan_space_cases, vector_space_law_cases
from tests.spaces._generated_helpers import assert_allclose, case_params, element, tolerances


CASES = vector_space_law_cases()


@pytest.mark.parametrize("case", case_params(CASES))
@pytest.mark.covers("VectorSpace.zeros", "VectorSpace.add", "VectorSpace.scale")
def test_generated_vector_space_laws(case):
    space = case.obj
    ref = case.reference
    x, y, z = (element(space, ref[name]) for name in "xyz")
    a, b = ref["a"], ref["b"]
    zero = space.zeros()

    assert_allclose(space, space.add(x, zero), x)
    assert_allclose(space, space.add(x, y), space.add(y, x))
    assert_allclose(space, space.add(space.add(x, y), z), space.add(x, space.add(y, z)))
    assert_allclose(space, space.scale(1, x), x)
    assert_allclose(
        space,
        space.scale(a, space.add(x, y)),
        space.add(space.scale(a, x), space.scale(a, y)),
    )
    assert_allclose(
        space,
        space.scale(a + b, x),
        space.add(space.scale(a, x), space.scale(b, x)),
    )
    assert_allclose(space, space.scale(a * b, x), space.scale(a, space.scale(b, x)))


def _coordinates(value):
    """C-order leaf coordinates as a NumPy reference, independent of SpaceCore."""
    if isinstance(value, sc.Element):
        value = value.value
    return np.concatenate([np.ravel(leaf) for leaf in optree.tree_leaves(value)])


ALL_CASES = tuple({case.id: case for case in (*CASES, *jordan_space_cases(check_level="standard"))}.values())


@pytest.mark.parametrize("case", case_params(ALL_CASES))
@pytest.mark.covers("Space.element", "Space.convert_element", "VectorSpace.ones")
def test_element_ownership_and_precision(case):
    space, raw = case.obj, case.reference["x"]
    x, ones = space.element(raw), space.ones()
    coords = _coordinates(raw)
    dtype = np.complex64 if np.iscomplexobj(coords) else np.float32
    target = sc.Context(space.ops, dtype)
    y = space.convert_element(x, target)
    if isinstance(space, sc.RealField):
        assert x is raw and ones.shape == y.shape == ()
    else:
        assert x.space is space and ones.space is space and y.space == space.convert(target)
    np.testing.assert_array_equal(_coordinates(x), coords, strict=True)
    np.testing.assert_array_equal(_coordinates(ones), np.ones_like(coords), strict=True)
    np.testing.assert_array_equal(_coordinates(y), coords.astype(dtype), strict=True)


@pytest.mark.parametrize("case", case_params(ALL_CASES))
@pytest.mark.covers("VectorSpace.zeros", "VectorSpace.add", "VectorSpace.scale", "VectorSpace.axpy")
def test_vector_operations_match_coordinate_arithmetic(case):
    space, ref = case.obj, case.reference
    x, y = ref["x"], ref["y"]
    cx, cy = _coordinates(x), _coordinates(y)
    x, y = element(space, x), element(space, y)
    for result, reference in (
        (space.zeros(), np.zeros_like(cx)), (space.add(x, y), cx + cy),
        (space.scale(2., x), 2 * cx), (space.axpy(2., x, y), 2 * cx + cy),
    ):
        np.testing.assert_allclose(_coordinates(result), reference)


@pytest.mark.parametrize("case", case_params([c for c in ALL_CASES if isinstance(c.obj, sc.CoordinateSpace)]))
@pytest.mark.covers("CoordinateSpace.flatten", "CoordinateSpace.unflatten", "CoordinateSpace.size",
                   "CoordinateSpace.flatten_batch", "CoordinateSpace.unflatten_batch", "CoordinateSpace.stacked",
                   "CoordinateSpace.pair", "CoordinateSpace.vpair", "CoordinateSpace.add_batch",
                   "CoordinateSpace.scale_batch")
def test_single_and_batched_coordinates_preserve_leaf_order(case):
    space, x, y = case.obj, case.reference["x"], case.reference["y"]
    cx, cy = _coordinates(x), _coordinates(y)
    rows = np.stack((cx, cy))
    batch = optree.tree_map(lambda a, b: np.stack((a, b)), x, y)
    assert space.size == cx.size and space.stacked(2).size == 2 * cx.size
    ex, ey, ebatch = space.element(x), space.element(y), space.stacked(2).element(batch)
    np.testing.assert_array_equal(space.flatten(ex), cx)
    np.testing.assert_allclose(_coordinates(space.unflatten(cx)), cx)
    np.testing.assert_array_equal(space.flatten_batch(ebatch), rows)
    for actual, expected in zip(optree.tree_leaves(space.unflatten_batch(rows).value), optree.tree_leaves(batch), strict=True):
        np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(space.flatten_batch(space.add_batch(ebatch, ebatch)), 2 * rows)
    np.testing.assert_allclose(space.flatten_batch(space.scale_batch(-.5, ebatch)), -.5 * rows)
    np.testing.assert_allclose(space.pair(x, ey), np.vdot(cx, cy).real, **_tolerance(space))
    np.testing.assert_allclose(space.vpair(x, ebatch), np.real(rows @ cx.conj()), **_tolerance(space))


def _tolerance(space):
    rtol, atol = tolerances(space.dtype)
    return {"rtol": rtol, "atol": atol}


@pytest.mark.parametrize("case", case_params([c for c in ALL_CASES if isinstance(c.obj, sc.InnerProductSpace)]))
@pytest.mark.covers("InnerProductSpace.norm", "InnerProductSpace.inner", "InnerProductSpace.real_inner",
                   "InnerProductSpace.is_euclidean", "InnerProductSpace.riesz", "InnerProductSpace.riesz_inverse",
                   "InnerProductSpace.dual_norm")
def test_euclidean_geometry_against_numpy(case):
    space, x, y = case.obj, case.reference["x"], case.reference["y"]
    cx, cy = _coordinates(x), _coordinates(y)
    assert space.is_euclidean
    ex, ey = element(space, x), element(space, y)
    np.testing.assert_allclose(space.inner(ex, ey), np.vdot(cx, cy), **_tolerance(space))
    np.testing.assert_allclose(space.real_inner(ex, ey), np.vdot(cx, cy).real, **_tolerance(space))
    np.testing.assert_allclose(space.norm(ex), np.linalg.norm(cx), **_tolerance(space))
    np.testing.assert_allclose(space.dual_norm(x), np.linalg.norm(cx), **_tolerance(space))
    np.testing.assert_allclose(_coordinates(space.riesz(ex)), cx)
    np.testing.assert_allclose(_coordinates(space.riesz_inverse(x)), cx)
