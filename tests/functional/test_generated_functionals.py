from __future__ import annotations

import numpy as np
import optree
import pytest

import spacecore as sc
from tests._helpers import to_numpy
from tests.generators import check_level_params, functional_cases


CASES = functional_cases()


def _assert_element_allclose(space, actual, expected, *, rtol=1e-12, atol=1e-12):
    np.testing.assert_allclose(
        to_numpy(space.flatten(actual)),
        to_numpy(space.flatten(space.element(expected))),
        rtol=rtol,
        atol=atol,
    )


def _tolerances(case_or_functional):
    functional = getattr(case_or_functional, "obj", case_or_functional)
    dtype = np.dtype(functional.dtype)
    if dtype in (np.dtype(np.float32), np.dtype(np.complex64)):
        return 2e-5, 2e-5
    return 1e-12, 1e-12


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
@pytest.mark.covers("Functional.value", "Functional.__call__")
def test_generated_functional_values_match_direct_references(case):
    rtol, atol = _tolerances(case)
    x = case.obj.domain.element(case.reference["x"])

    np.testing.assert_allclose(
        to_numpy(case.obj.value(x)),
        case.reference["value"],
        rtol=rtol,
        atol=atol,
    )
    np.testing.assert_allclose(
        to_numpy(case.obj(x)),
        case.reference["value"],
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.parametrize(
    "case",
    [case for case in CASES if "gradient" in case.capabilities],
    ids=lambda case: case.id,
)
@pytest.mark.covers("Functional.grad", "Functional.value_and_grad")
def test_generated_functional_gradients_match_analytic_references(case):
    rtol, atol = _tolerances(case)
    x = case.obj.domain.element(case.reference["x"])
    value, gradient = case.obj.value_and_grad(x)
    np.testing.assert_allclose(to_numpy(value), case.reference["value"], rtol=rtol, atol=atol)
    _assert_element_allclose(case.reference["domain"], gradient, case.reference["gradient"], rtol=rtol, atol=atol)
    actual = case.obj.grad(x)
    _assert_element_allclose(
        case.reference["domain"],
        actual,
        case.reference["gradient"],
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.parametrize(
    "case",
    [
        case
        for case in CASES
        if "gradient" in case.capabilities
        and "real" in case.capabilities
        and case.reference["kind"] != "zero"
    ],
    ids=lambda case: case.id,
)
@pytest.mark.covers("Functional.derivative_at", "Functional.value_and_derivative", "Functional.differential")
def test_real_generated_gradients_satisfy_directional_derivative_identity(case):
    functional = case.obj
    domain = functional.domain
    x = domain.element(case.reference["x"])
    direction = domain.unflatten(functional.ctx.asarray([0.25, -0.5, 0.75]))
    eps = 1e-6
    plus = domain.axpy(eps, direction, x)
    minus = domain.axpy(-eps, direction, x)
    finite_difference = (functional.value(plus) - functional.value(minus)) / (2.0 * eps)
    metric_derivative = domain.inner(functional.grad(x), direction)
    covector = functional.differential(x)
    value, derivative = functional.value_and_derivative(x)
    np.testing.assert_allclose(to_numpy(value), case.reference["value"], rtol=2e-8)
    for predicted in (domain.pair(covector, direction), functional.derivative_at(x)(direction),
                      derivative(direction)):
        np.testing.assert_allclose(to_numpy(predicted), to_numpy(finite_difference), rtol=2e-8, atol=2e-8)

    np.testing.assert_allclose(
        to_numpy(finite_difference), to_numpy(metric_derivative), rtol=2e-8, atol=2e-8
    )


@pytest.mark.parametrize(
    "case",
    [
        case
        for case in CASES
        if "weighted" in case.capabilities
        and case.reference["kind"] in {"linear", "quadratic"}
    ],
    ids=lambda case: case.id,
)
def test_weighted_functional_gradient_is_metric_not_coordinate_gradient(case):
    gradient = to_numpy(case.obj.domain.flatten(case.obj.domain.element(case.reference["gradient"])))
    coordinate_gradient = to_numpy(
        case.obj.domain.flatten(case.obj.domain.element(case.reference["coordinate_gradient"]))
    )

    assert not np.allclose(gradient, coordinate_gradient)
    _assert_element_allclose(
        case.obj.domain,
        case.obj.grad(case.obj.domain.element(case.reference["x"])),
        case.reference["gradient"],
    )


@pytest.mark.parametrize(
    "case",
    [case for case in CASES if "pullback" in case.reference],
    ids=lambda case: case.id,
)
def test_generated_pullbacks_match_value_and_gradient_identities(case):
    pullback = case.reference["pullback"]
    operator = case.reference["operator"]
    x = pullback.domain.element(case.reference["pullback_x"])
    rtol, atol = _tolerances(case)

    np.testing.assert_allclose(
        to_numpy(pullback.value(x)),
        to_numpy(case.obj.value(operator.apply(x))),
        rtol=rtol,
        atol=atol,
    )
    np.testing.assert_allclose(
        to_numpy(pullback.value(x)),
        case.reference["pullback_value"],
        rtol=rtol,
        atol=atol,
    )
    _assert_element_allclose(
        pullback.domain,
        pullback.grad(x),
        case.reference["pullback_gradient"],
        rtol=rtol,
        atol=atol,
    )

    target_ctx = case.reference["target_ctx"]
    converted = pullback.convert(target_ctx)
    converted_x = converted.domain.unflatten(
        target_ctx.asarray(pullback.domain.flatten(x))
    )
    converted_rtol, converted_atol = _tolerances(converted)
    np.testing.assert_allclose(
        to_numpy(converted.value(converted_x)),
        case.reference["pullback_value"],
        rtol=converted_rtol,
        atol=converted_atol,
    )


@pytest.mark.parametrize(
    "case",
    [case for case in CASES if case.reference["kind"] == "composed"],
    ids=lambda case: case.id,
)
def test_generic_composed_functional_is_a_value_pullback(case):
    x = case.obj.domain.element(case.reference["x"])
    source = case.reference["source_functional"]
    operator = case.reference["operator"]

    np.testing.assert_allclose(
        to_numpy(case.obj.value(x)),
        to_numpy(source.value(operator.apply(x))),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "case",
    [case for case in CASES if "conversion" in case.capabilities],
    ids=lambda case: case.id,
)
@pytest.mark.covers("Functional.convert")
def test_generated_functional_conversion_preserves_reference_behavior(case):
    target_ctx = case.reference["target_ctx"]
    converted = case.obj.convert(target_ctx)
    source_flat = case.obj.domain.flatten(case.obj.domain.element(case.reference["x"]))
    converted_x = converted.domain.unflatten(target_ctx.asarray(source_flat))
    rtol, atol = _tolerances(converted)

    np.testing.assert_allclose(
        to_numpy(converted.value(converted_x)),
        case.reference["value"],
        rtol=rtol,
        atol=atol,
    )
    assert converted.ctx == target_ctx
    assert converted.domain.dtype == target_ctx.dtype


def test_functional_generator_records_check_level_and_required_reference_fields():
    cases = functional_cases(dtypes=(np.float64,), check_levels=sc.CHECK_LEVELS)

    assert {case.reference["check_level"] for case in cases} == set(sc.CHECK_LEVELS)
    for case in cases:
        assert case.reference["domain"] == case.obj.domain
        assert "x" in case.reference
        assert "value" in case.reference
        assert "gradient" in case.reference


def test_none_skips_optional_functional_input_membership_checks():
    ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
    domain = sc.DenseCoordinateSpace((2,), ctx, check_level="none")
    functional = sc.MatrixFreeLinearFunctional(
        lambda _x: ctx.asarray(3.0), domain, ctx, check_level="none"
    )

    np.testing.assert_allclose(functional.value(domain.element(ctx.asarray([1.0, 2.0, 3.0]))), 3.0)


@pytest.mark.parametrize("check_level", check_level_params(("cheap", "standard", "strict")))
def test_checked_functional_levels_reject_wrong_input_shape(check_level):
    ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
    domain = sc.DenseCoordinateSpace((2,), ctx, check_level=check_level)
    functional = sc.MatrixFreeLinearFunctional(
        lambda _x: ctx.asarray(3.0), domain, ctx, check_level=check_level
    )

    with pytest.raises(TypeError, match="Expected shape"):
        domain.element(ctx.asarray([1.0, 2.0, 3.0]))
    with pytest.raises(sc.SpaceValidationError):
        functional.value(sc.DenseCoordinateSpace((3,), ctx).zeros())


def test_cheap_functional_checks_reject_field_and_dtype_mismatch():
    ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
    domain = sc.DenseCoordinateSpace((2,), ctx, check_level="cheap")
    functional = sc.InnerProductFunctional(
        domain.element(ctx.asarray([1.0, 2.0])), domain, ctx, check_level="cheap"
    )

    with pytest.raises(TypeError, match="real scalar field"):
        domain.element(np.asarray([1.0 + 1.0j, 2.0], dtype=np.complex128))
    with pytest.raises(TypeError, match="Expected dtype"):
        domain.element(np.asarray([1.0, 2.0], dtype=np.float32))
    for dtype in (np.complex128, np.float32):
        other = domain.convert(sc.Context(sc.NumpyOps(), dtype))
        with pytest.raises(sc.SpaceValidationError):
            functional.value(other.zeros())


@pytest.mark.parametrize("check_level", check_level_params(("standard", "strict")))
def test_standard_functional_checks_reject_nonscalar_output(check_level):
    ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
    domain = sc.DenseCoordinateSpace((2,), ctx, check_level=check_level)
    functional = sc.MatrixFreeLinearFunctional(
        lambda x: x, domain, ctx, check_level=check_level
    )

    with pytest.raises(ValueError, match="Expected scalar output"):
        functional.value(domain.element(ctx.asarray([1.0, 2.0])))


@pytest.mark.parametrize("check_level", check_level_params())
def test_pullback_domain_codomain_mismatch_is_always_rejected(check_level):
    ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
    with sc.use_check_level(check_level):
        domain = sc.DenseCoordinateSpace((2,), ctx)
        wrong_codomain = sc.DenseCoordinateSpace((3,), ctx)
        functional = sc.InnerProductFunctional(domain.element(ctx.asarray([1.0, 2.0])), domain, ctx)
        operator = sc.DenseLinOp(
            ctx.asarray([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
            domain,
            wrong_codomain,
            ctx,
        )

    with pytest.raises(ValueError, match="A.codomain == F.domain"):
        functional.compose(operator)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
@pytest.mark.covers("Functional.assert_domain", "Functional.vvalue")
def test_functional_domain_and_batched_values(case):
    f, ref = case.obj, case.reference
    f.assert_domain(f.domain.element(ref["x"]))
    with pytest.raises(sc.SpaceValidationError):
        f.assert_domain(object())
    batch = f.domain.stacked(2).element(optree.tree_map(lambda v: np.stack((v, v)), ref["x"]))
    np.testing.assert_allclose(f.vvalue(batch), [ref["value"], ref["value"]])


@pytest.mark.parametrize("case", [c for c in CASES if "gradient" in c.capabilities], ids=lambda case: case.id)
@pytest.mark.covers("Functional.vgrad")
def test_batched_gradients_match_analytic_references(case):
    f, ref = case.obj, case.reference
    batch = f.domain.stacked(2).element(optree.tree_map(lambda v: np.stack((v, v)), ref["x"]))
    if isinstance(f, (sc.ConstantFunctional, sc.ProductFunctional, sc.ScaledFunctional,
                      sc.SumFunctional, sc.ZeroFunctional)):
        with pytest.raises(NotImplementedError, match="vgrad"):
            f.vgrad(batch)
        return
    actual = f.domain.flatten_batch(f.vgrad(batch))
    expected = np.stack((f.domain.flatten(f.domain.element(ref["gradient"])),) * 2)
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("case", [c for c in CASES if np.isfinite(c.reference["value"])], ids=lambda case: case.id)
@pytest.mark.covers("Algebraic.__add__", "Algebraic.__radd__", "Algebraic.__sub__", "Algebraic.__rsub__",
                   "Algebraic.__neg__", "Algebraic.__mul__", "Algebraic.__rmul__", "Algebraic.__matmul__",
                   "Algebraic.__rmatmul__", "Functional.compose")
def test_functional_algebra_agrees_with_scalar_arithmetic(case):
    f, x, value = case.obj, case.obj.domain.element(case.reference["x"]), case.reference["value"]
    identity = sc.IdentityLinOp(f.domain)
    for objective, target in ((f + 2, value + 2), (2 + f, 2 + value),
                              (f - 2, value - 2), (2 - f, 2 - value),
                              (-f, -value), (f * .5, value / 2), (2 * f, 2 * value),
                              (f @ identity, value), (f.compose(identity), value)):
        np.testing.assert_allclose(objective(x), target, rtol=2e-6, atol=2e-6)
    with pytest.raises(TypeError):
        _ = object() @ f


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
@pytest.mark.covers("Functional.prox", "Functional.conjugate_prox")
def test_exact_prox_rules_for_generated_objectives(case):
    f, x, t = case.obj, case.reference["x"], .7
    point = f.domain.element(x)
    if isinstance(f, (sc.ZeroFunctional, sc.ConstantFunctional)):
        primal, dual = x, np.zeros_like(x)
    elif isinstance(f, sc.SquaredL2NormFunctional):
        primal, dual = x / (1 + t), x / (1 + t)
    elif isinstance(f, sc.IndicatorFunctional):
        # The generated set is the nonnegative orthant in a diagonal metric.
        primal, dual = np.maximum(x, 0), np.minimum(x, 0)
    else:
        # The generator uses p=2, two nonconstant summands and scaled linear functionals.
        for evaluate in (f.prox, f.conjugate_prox):
            with pytest.raises(sc.CapabilityError):
                evaluate(point, t)
        return
    np.testing.assert_allclose(f.prox(point, t).value, primal, rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(f.conjugate_prox(point, t).value, dual, rtol=2e-6, atol=2e-6)
