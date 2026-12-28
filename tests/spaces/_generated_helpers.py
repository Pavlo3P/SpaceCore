from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pytest

import spacecore as sc
from tests._helpers import to_numpy


def case_params(cases: Iterable[Any]) -> tuple[Any, ...]:
    return tuple(pytest.param(case, id=case.id) for case in cases)


def tolerances(dtype: Any) -> tuple[float, float]:
    real_dtype = np.empty((), dtype=np.dtype(dtype)).real.dtype
    return (2e-5, 2e-6) if real_dtype == np.dtype(np.float32) else (1e-10, 1e-11)


def element(space: sc.Space, value: Any) -> Any:
    """Return raw reference data as an element of ``space``; an element passes through."""
    return value if isinstance(value, sc.Element) else space.element(value)


def batch(space: sc.VectorSpace, values: Any, count: int = 2) -> Any:
    """Return a raw leading-axis batch as an element of ``space.stacked(count)``."""
    return element(space.stacked(count), values)


def assert_allclose(space: sc.VectorSpace, actual: Any, expected: Any) -> None:
    rtol, atol = tolerances(space.dtype)
    raw = not isinstance(expected, sc.Element)
    if raw and not isinstance(space, sc.TreeSpace) and not space.ops.is_dense(expected):
        expected = space.ctx.asarray(expected)
    actual, expected = element(space, actual), element(space, expected)
    np.testing.assert_allclose(
        to_numpy(space.flatten(actual) if isinstance(space, sc.CoordinateSpace) else actual),
        to_numpy(space.flatten(expected) if isinstance(space, sc.CoordinateSpace) else expected),
        rtol=rtol,
        atol=atol,
    )


def assert_batch_allclose(space: sc.CoordinateSpace, actual: Any, expected: Any) -> None:
    rtol, atol = tolerances(space.dtype)
    np.testing.assert_allclose(
        to_numpy(space.flatten_batch(batch(space, actual))),
        to_numpy(space.flatten_batch(batch(space, expected))),
        rtol=rtol,
        atol=atol,
    )


def batch_item(space: sc.CoordinateSpace, values: Any, index: int) -> Any:
    """Return copy ``index`` of a batch, raw or an element of the stack, as an element of ``space``."""
    if isinstance(values, sc.Element):
        values = values.value
    if isinstance(space, sc.TreeSpace):
        return space.element(space.unflatten_tree(tuple(leaf[index] for leaf in space.flatten_tree(values))))
    value = values[index]
    return space.element(space.ctx.asarray(value) if space.shape == () else value)


def convert_element(space: sc.CoordinateSpace, value: Any, target: sc.CoordinateSpace) -> Any:
    """Return raw ``value`` of ``space`` as an element of ``target``, moved through its coordinates."""
    coordinates = to_numpy(space.flatten(element(space, value)))
    return target.unflatten(target.ctx.asarray(coordinates))
