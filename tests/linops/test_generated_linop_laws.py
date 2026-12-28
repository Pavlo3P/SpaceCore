from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import spacecore as sc
from tests._helpers import to_numpy
from tests.generators import (
    backend_linop_cases,
    context_params,
    linop_cases,
    sparse_linop_case,
)


STANDARD_CASES = linop_cases()
CHECK_LEVEL_CASES = linop_cases(
    dtypes=(np.float64,),
    check_levels=sc.CHECK_LEVELS,
    include_weighted=False,
)


def _params(cases):
    return tuple(pytest.param(case, marks=case.marks, id=case.id) for case in cases)


def _assert_allclose(actual: Any, expected: Any, *, rtol: float = 1e-6) -> None:
    actual = to_numpy(actual)
    if isinstance(expected, tuple):
        assert isinstance(actual, tuple)
        assert len(actual) == len(expected)
        for actual_leaf, expected_leaf in zip(actual, expected):
            _assert_allclose(actual_leaf, expected_leaf, rtol=rtol)
        return
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=rtol)


def _convert_value(value: Any, ctx: sc.Context) -> Any:
    if isinstance(value, tuple):
        return tuple(_convert_value(leaf, ctx) for leaf in value)
    return ctx.asarray(value)


@pytest.mark.parametrize("case", _params(STANDARD_CASES))
@pytest.mark.covers("LinOp.apply", "LinOp.rapply", "LinOp.__call__", "LinOp.adjoint_apply")
def test_generated_apply_and_rapply_match_references(case):
    op = case.obj
    reference = case.reference

    x = op.domain.element(reference["x"])
    y = op.codomain.element(reference["y"])
    _assert_allclose(op.apply(x).value, reference["expected_apply"])
    _assert_allclose(op.rapply(y).value, reference["expected_rapply"])
    _assert_allclose(op(x).value, reference["expected_apply"])
    _assert_allclose(op.adjoint_apply(y).value, reference["expected_rapply"])


@pytest.mark.parametrize("case", _params(STANDARD_CASES))
@pytest.mark.covers("LinOp.H", "LinOp.adjoint")
def test_generated_metric_adjoint_and_structural_adjoint_laws(case):
    op = case.obj
    x = op.domain.element(case.reference["x"])
    y = op.codomain.element(case.reference["y"])

    lhs = op.codomain.inner(op.apply(x), y)
    rhs = op.domain.inner(x, op.rapply(y))
    _assert_allclose(lhs, rhs)
    _assert_allclose(op.H.apply(y).value, op.rapply(y).value)
    _assert_allclose(op.H.H.apply(x).value, op.apply(x).value)
    assert op.H.H is op
    _assert_allclose(op.adjoint().apply(y).value, case.reference["expected_rapply"])


@pytest.mark.parametrize("case", _params(
    [c for c in STANDARD_CASES if c.reference["reference_matrix"] is not None]
))
@pytest.mark.covers("LinOp.to_matrix", "LinOp.to_dense")
def test_generated_materialization_matches_reference(case):
    op = case.obj
    matrix = case.reference["reference_matrix"]
    _assert_allclose(op.to_matrix(), matrix)
    _assert_allclose(op.to_dense(), matrix.reshape(op.codomain.shape + op.domain.shape))


@pytest.mark.parametrize("case", _params(
    [c for c in STANDARD_CASES if c.reference["supports_conversion"] and c.reference["target_ctx"] is not None]
))
@pytest.mark.covers("LinOp.convert")
def test_generated_conversion_preserves_behavior(case):
    op = case.obj
    reference = case.reference
    target_ctx = reference["target_ctx"]
    converted = op.convert(target_ctx)
    converted_x = converted.domain.element(_convert_value(reference["x"], target_ctx))
    converted_y = converted.codomain.element(_convert_value(reference["y"], target_ctx))
    _assert_allclose(converted.apply(converted_x).value, reference["expected_apply"], rtol=2e-5)
    _assert_allclose(converted.rapply(converted_y).value, reference["expected_rapply"], rtol=2e-5)


@pytest.mark.parametrize("case", _params(STANDARD_CASES))
@pytest.mark.covers(
    "LinOp.__add__", "LinOp.__radd__", "LinOp.__sub__", "LinOp.__rsub__", "LinOp.__mul__",
    "LinOp.__rmul__", "LinOp.__neg__", "LinOp.__matmul__", "LinOp.__rmatmul__", "LinOp.fuse",
)
def test_generated_algebraic_identity_laws(case):
    op = case.obj
    x = op.domain.element(case.reference["x"])
    expected = case.reference["expected_apply"]

    _assert_allclose((sc.IdentityLinOp(op.codomain) @ op).apply(x).value, expected)
    _assert_allclose((op @ sc.IdentityLinOp(op.domain)).apply(x).value, expected)
    _assert_allclose((op + sc.ZeroLinOp(op.domain, op.codomain)).apply(x).value, expected)
    _assert_allclose((1 * op).apply(x).value, expected)
    _assert_allclose((op + op).apply(x).value, op.codomain.scale(2, op.apply(x)).value)
    _assert_allclose((2 * op).apply(x).value, op.codomain.scale(2, op.apply(x)).value)
    reverse_identity = op.__rmatmul__(sc.IdentityLinOp(op.codomain))
    _assert_allclose(reverse_identity.apply(x).value, expected)
    _assert_allclose((0 + op).apply(x).value, expected)
    _assert_allclose((op * 2 - op).apply(x).value, expected)
    for signed in (-op, 0 - op):
        _assert_allclose(signed.apply(x).value, op.codomain.scale(-1, op.codomain.element(expected)).value)
    _assert_allclose(op.fuse().apply(x).value, expected)


def _check_actions(case, *, rtol):
    op, ref = case.obj, case.reference
    x = op.domain.element(ref["x"])
    y = op.codomain.element(ref["y"])
    _assert_allclose(op.apply(x).value, ref["expected_apply"], rtol=rtol)
    _assert_allclose(op.rapply(y).value, ref["expected_rapply"], rtol=rtol)


def _check_batch_actions(case, *, rtol):
    op, ref = case.obj, case.reference
    xs = op.domain.stacked(2).element(ref["batch_x"])
    ys = op.codomain.stacked(2).element(ref["batch_y"])
    forward, reverse = op.vapply(xs), op.rvapply(ys)
    assert forward.space == ys.space
    assert reverse.space == xs.space
    _assert_allclose(forward.value, ref["expected_vapply"], rtol=rtol)
    _assert_allclose(reverse.value, ref["expected_rvapply"], rtol=rtol)


@pytest.mark.parametrize("case", _params(CHECK_LEVEL_CASES))
@pytest.mark.covers("LinOp.vapply", "LinOp.rvapply")
def test_generated_batching_matches_references_at_every_check_level(case):
    assert case.reference["supports_batching"]
    _check_actions(case, rtol=1e-6)
    _check_batch_actions(case, rtol=1e-6)


@pytest.mark.parametrize("ctx", context_params())
def test_generated_portable_families_run_on_supported_backends(ctx):
    for case in backend_linop_cases(ctx):
        _check_actions(case, rtol=2e-5)
        _check_batch_actions(case, rtol=2e-5)


@pytest.mark.parametrize("ctx", context_params())
def test_generated_sparse_family_skips_when_backend_sparse_is_unavailable(ctx):
    try:
        case = sparse_linop_case(ctx)
    except (AttributeError, ImportError, NotImplementedError, RuntimeError, TypeError, ValueError) as exc:
        pytest.skip(f"{ctx.ops.family} sparse arrays are unavailable: {exc}")
    _check_actions(case, rtol=2e-5)


def test_generated_inventory_covers_every_concrete_public_family():
    covered = {type(case.obj) for case in STANDARD_CASES}
    assert covered == {
        sc.DenseLinOp,
        sc.SparseLinOp,
        sc.DiagonalLinOp,
        sc.IdentityLinOp,
        sc.ZeroLinOp,
        sc.MatrixFreeLinOp,
        sc.ComposedLinOp,
        sc.SumLinOp,
        sc.ScaledLinOp,
        sc.BlockDiagonalLinOp,
        sc.BlockMatrixLinOp,
    }
