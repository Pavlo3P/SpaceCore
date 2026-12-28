"""Proximal optimality, Hilbert conjugacy, extension, and capability boundaries."""
import numpy as np
import pytest

import spacecore as sc
from spacecore.mapping import register
from tests._helpers import to_numpy


def space(backend="numpy", weighted=True, level="standard"):
    if backend == "jax":
        pytest.importorskip("jax")
        ops, dtype = sc.JaxOps(), np.float32
    elif backend == "torch":
        torch = pytest.importorskip("torch")
        ops, dtype = sc.TorchOps(), torch.float64
    else:
        ops, dtype = sc.NumpyOps(), np.float64
    ctx = sc.Context(ops, dtype)
    geometry = sc.WeightedInnerProduct(ctx.asarray([2., 5., 3.])) if weighted else None
    return sc.DenseCoordinateSpace((3,), ctx, geometry=geometry, check_level=level)


def array(X, value):
    assert value.space == X
    return np.asarray(to_numpy(value.value))


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("weighted", [False, True])
def test_proximal_kkt_and_hilbert_conjugate(backend, weighted):
    X = space(backend, weighted)
    x = X.element(X.ctx.asarray([-2., .05, 3.]))
    weights = np.array([2., 5., 3.]) if weighted else np.ones(3)
    step, coefficient = .7, 1.3
    f = coefficient * sc.L1NormFunctional(X) + 2.0
    z = array(X, f.prox(x=x, step=step))
    subgrad = weights * (array(X, x) - z) / step
    active = np.abs(z) > 1e-7
    np.testing.assert_allclose(subgrad[active], coefficient * np.sign(z[active]), atol=2e-6)
    assert np.all(np.abs(subgrad[~active]) <= coefficient + 1e-6)

    # The Hilbert conjugate's feasible set is |w_i p_i| <= coefficient.
    p = array(X, f.conjugate_prox(x, step))
    np.testing.assert_allclose(p, np.clip(array(X, x), -coefficient / weights,
                                         coefficient / weights), atol=2e-6)
    quadratic = sc.SquaredL2NormFunctional(X)
    np.testing.assert_allclose(array(X, quadratic.prox(x, step)), array(X, x)/(1+step), atol=1e-6)


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_projection_indicator_polar_identity_and_conversion(backend):
    X = space(backend)
    C = sc.NonnegativeOrthant(X)
    f = sc.IndicatorFunctional(C)
    x = X.element(X.ctx.asarray([-2., .5, 3.]))
    z = f.prox(x, .4)
    np.testing.assert_allclose(array(X, z), [0, .5, 3])
    assert bool(C.contains(z))
    assert float(f(z)) == 0
    assert np.isinf(float(f(x)))
    np.testing.assert_allclose(array(X, f.conjugate_prox(x, .4)), [-2, 0, 0], atol=1e-6)
    # Projection variational inequality over independent feasible points.
    rng = np.random.default_rng(2)
    for y in rng.uniform(0, 4, size=(10, 3)):
        assert float(X.inner(X.axpy(-1, z, x), X.axpy(-1, z, X.element(X.ctx.asarray(y))))) <= 1e-6
    converted = f.convert(sc.Context(sc.NumpyOps(), np.float64))
    assert float(converted(converted.domain.element(converted.domain.ctx.asarray([1., 2., 3.])))) == 0


@pytest.mark.parametrize("step", [0., -1., float("nan"), float("inf"), 1j, [1.]])
def test_invalid_steps(step):
    X = space()
    f = sc.SquaredL2NormFunctional(X)
    for method in (f.prox, f.conjugate_prox):
        with pytest.raises(ValueError, match="step"):
            method(X.zeros(), step)


def test_no_fictitious_rules_or_silent_geometry():
    X = space()
    x = X.zeros()
    f = sc.L1NormFunctional(X)
    for unsupported in (f + sc.SquaredL2NormFunctional(X), f @ sc.IdentityLinOp(X),
                        sc.LpNormFunctional(X, 3)):
        with pytest.raises(sc.CapabilityError):
            unsupported.prox(x, .5)
    with pytest.raises(ValueError):
        (-f).prox(x, .5)

    class UnspecifiedRiesz(sc.InnerProduct):
        def inner(self, ops, x, y):
            return 2 * ops.vdot(x, y)

    geometry = UnspecifiedRiesz()
    Y = sc.DenseCoordinateSpace((3,), X.ctx, geometry=geometry)
    y = Y.zeros()
    with pytest.raises(sc.CapabilityError, match="riesz"):
        Y.riesz(y)
    with pytest.raises(sc.CapabilityError, match="riesz"):
        Y.riesz_inverse(y.value)
    with pytest.raises(sc.CapabilityError):
        sc.L1NormFunctional(Y).prox(y, 1.)
    with pytest.raises(sc.CapabilityError):
        sc.NonnegativeOrthant(Y)
    # The squared *space* norm has a prox even for a full metric.
    np.testing.assert_allclose(sc.SquaredL2NormFunctional(Y).prox(y, 1.).value, y.value / 2)


def test_rule_specificity_and_missing_native_initialization():
    class Custom(sc.SquaredL2NormFunctional):
        pass

    X = space()
    register("prox", Custom, object, lambda f, g, x, t: f.domain._scale_core(1/(1+t), x))
    register("prox", Custom, sc.WeightedInnerProduct,
             lambda f, g, x, t: f.domain._scale_core(1/(1+t), x))
    x = X.element(X.ctx.asarray([1., 2., 3.]))
    np.testing.assert_allclose(Custom(X).prox(x, 1.).value, [.5, 1, 1.5])
    from tests.linalg.test_native_krylov import PairSpace
    N = PairSpace(X.ctx)  # native: no shape, no ones(), no flatten
    K = sc.MatrixFreeLinOp(lambda x: x, lambda x: x, N, N, N.ctx)
    with pytest.raises(sc.CapabilityError, match="x0"):
        sc.power_iteration(K.H @ K, maxiter=4)
    with pytest.raises(sc.CapabilityError, match="maxiter"):
        sc.cg(K.H @ K, N.zeros())


@pytest.mark.parametrize("level", ["none", pytest.param("standard", marks=pytest.mark.regression("jax-prox-step"))])
def test_jit_dynamic_steps_and_indicator_pytree(level):
    jax = pytest.importorskip("jax")
    X = space("jax", level=level)
    f = 1.3 * sc.L1NormFunctional(X)
    g = sc.IndicatorFunctional(sc.NonnegativeOrthant(X))
    x = X.element(X.ctx.asarray([-2., .1, 3.]))

    def run(x, t):
        return f.prox(x, t), f.conjugate_prox(x, t), g.prox(x, t)

    for step in (.2, .7):
        eager = run(x, step)
        compiled = jax.jit(run)(x, X.ctx.asarray(step))
        for a, b in zip(eager, compiled):
            np.testing.assert_allclose(array(X, a), array(X, b), atol=1e-6)
    # Geometry and indicator survive being passed as compiled arguments too.
    out = jax.jit(lambda indicator, x, t: indicator.prox(x, t))(g, x, X.ctx.asarray(.3))
    np.testing.assert_allclose(array(X, out), [0, .1, 3], atol=1e-6)


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.covers("L1NormFunctional")
def test_complex_l1_uses_real_metric_weights(backend):
    base = space(backend)
    dtype = base.ops.complex_dtype(base.dtype)
    ctx = sc.Context(base.ops, dtype)
    X = sc.DenseCoordinateSpace((3,), ctx,
                               geometry=sc.WeightedInnerProduct(ctx.asarray([2., 5., 3.])))
    x = X.element(ctx.asarray([3+4j, 0j, -1+2j]))
    f, step = sc.L1NormFunctional(X), .7
    z = array(X, f.prox(x, step))
    weights, x_np = np.array([2., 5., 3.]), array(X, x)
    # Nonzero-coordinate subgradient optimality in the real Hilbert pairing.
    active = np.abs(z) > 0
    np.testing.assert_allclose((weights*(x_np-z)/step)[active], z[active]/np.abs(z[active]), atol=2e-6)


def test_checked_array_steps_and_missing_membership():
    X = space()
    f = sc.SquaredL2NormFunctional(X)
    for t in (-1., 0., np.nan):
        with pytest.raises(ValueError):
            f.prox(X.zeros(), X.ctx.asarray(t))

    class ProjectionOnly(sc.NonnegativeOrthant):
        def _contains_core(self, x):
            return None

    indicator = sc.IndicatorFunctional(ProjectionOnly(X))
    np.testing.assert_allclose(indicator.prox(X.zeros(), 1.).value, X.zeros().value)
    with pytest.raises(sc.CapabilityError, match="membership"):
        indicator(X.zeros())


@pytest.mark.regression("stacked-weighted-prox")
@pytest.mark.covers("LpNormFunctional.prox")
def test_stacked_l1_prox_uses_per_copy_weights():
    X = space()
    S = X.stacked(2)
    x = np.array([[1., -2., 3.], [-1., 0., 2.]])
    expected = np.sign(x) * np.maximum(np.abs(x) - 1. / np.array([2., 5., 3.]), 0.)
    np.testing.assert_allclose(sc.L1NormFunctional(S).prox(S.element(x), 1.).value, expected)


@pytest.mark.regression("tree-coordinate-norm")
@pytest.mark.covers("LpNormFunctional.__call__", "LpNormFunctional.grad", "LpNormFunctional.vvalue")
def test_tree_norm_gradient_and_prox_match_flat_coordinates():
    X = space()
    T = sc.TreeSpace.from_template({"pair": (0, 0)}, (X, X))
    x = T.element({"pair": (np.array([1., 2., -3.]), np.array([-1., 3., 4.]))})
    f = sc.L1NormFunctional(T)
    coords = T.flatten(x)
    w = np.tile([2., 5., 3.], 2)
    np.testing.assert_allclose(f(x), np.linalg.norm(coords, ord=1))
    np.testing.assert_allclose(T.flatten(f.grad(x)), np.sign(coords) / w)
    np.testing.assert_allclose(T.flatten(f.prox(x, .5)), np.sign(coords) * (np.abs(coords) - .5 / w))
    xs = T.stacked(2).element({"pair": tuple(np.stack([v, -2*v]) for v in x.value["pair"])})
    np.testing.assert_allclose(f.vvalue(xs), f(x) * np.array([1., 2.]))


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("level", [
    "none",
    pytest.param("standard", marks=pytest.mark.regression("jax-prox-step")),
])
def test_dynamic_step_with_cheap_trace_checks(backend, level):
    X = space(backend, weighted=False, level=level)
    f = sc.L1NormFunctional(X, check_level=level)
    x = X.element(X.ctx.asarray([-2., .25, 3.]))
    if backend == "jax":
        import jax
        compiled = jax.jit(f.prox)
    else:
        import torch
        compiled = torch.compile(f.prox, fullgraph=True)

    previous = sc.get_traced_check_level()
    try:
        sc.set_traced_check_level("cheap")
        for step in (.125, .75):
            expected = np.sign([-2., .25, 3.]) * np.maximum(np.abs([-2., .25, 3.]) - step, 0.)
            np.testing.assert_allclose(array(X, compiled(x, X.ctx.asarray(step))), expected)
    finally:
        sc.set_traced_check_level(previous)

    if level == "standard":
        with pytest.raises(ValueError, match="step"):
            f.prox(x, X.ctx.asarray(-.25))


@pytest.mark.covers("Set", "NonnegativeOrthant", "Set.project", "NonnegativeOrthant.project",
                   "Set.contains", "NonnegativeOrthant.contains", "CapabilityError")
def test_optional_projection_and_nonnegative_orthant():
    ctx = sc.Context(sc.NumpyOps(), np.float64)
    X = sc.DenseCoordinateSpace((2,), ctx)
    x = X.element(ctx.asarray([-4., 2.]))
    class UnprojectedSet(sc.Set):
        _fields = ("ambient", "check_level")

    base = UnprojectedSet(X)
    assert base.contains(x) is None
    with pytest.raises(sc.CapabilityError, match="projection"):
        base.project(x)
    C = sc.NonnegativeOrthant(X)
    assert not C.contains(x) and C.contains(X.element(ctx.asarray([0., 3.])))
    np.testing.assert_array_equal(C.project(x).value, [0., 2.])


@pytest.mark.covers("Set.ctx", "Set.ops", "Set.dtype", "Set.check_level", "Set.same_math", "Set.convert",
                   "Set.tree_flatten", "Set.tree_unflatten", "NonnegativeOrthant.ctx", "NonnegativeOrthant.ops",
                   "NonnegativeOrthant.dtype", "NonnegativeOrthant.check_level", "NonnegativeOrthant.same_math",
                   "NonnegativeOrthant.convert", "NonnegativeOrthant.tree_flatten", "NonnegativeOrthant.tree_unflatten",
                   "IndicatorFunctional.__hash__")
def test_orthant_roundtrip_moves_the_metric_and_keeps_the_projection():
    ctx = sc.Context(sc.NumpyOps(), np.float64)
    X = sc.DenseCoordinateSpace((2,), ctx, geometry=sc.WeightedInnerProduct(ctx.asarray([2., 4.])))
    C = sc.NonnegativeOrthant(X)
    children, aux = C.tree_flatten()
    rebuilt = type(C).tree_unflatten(aux, children)
    assert C.same_math(rebuilt) and rebuilt.ambient == X
    assert C.ctx == ctx and C.ops.family == "numpy" and C.dtype == np.float64 and C.check_level == "standard"
    target = sc.Context(sc.NumpyOps(), np.float32)
    converted = rebuilt.convert(target)
    assert converted.ctx == target and converted.ambient.dtype == np.float32
    np.testing.assert_array_equal(converted.ambient.geometry.weights, [2., 4.])
    x = converted.ambient.element(target.asarray([-2., 3.]))
    np.testing.assert_allclose(converted.project(x).value, [0., 3.])
    f = sc.IndicatorFunctional(C)
    assert {f: "indicator"}[f] == "indicator"


@pytest.mark.covers("IndicatorFunctional.derivative_at", "IndicatorFunctional.differential",
                   "IndicatorFunctional.value_and_derivative", "IndicatorFunctional.grad",
                   "IndicatorFunctional.vgrad", "IndicatorFunctional.value_and_grad")
def test_indicator_reports_its_missing_derivative_capability():
    ctx = sc.Context(sc.NumpyOps(), np.float64)
    X = sc.DenseCoordinateSpace((2,), ctx)
    f = sc.IndicatorFunctional(sc.NonnegativeOrthant(X))
    x = X.element(ctx.asarray([1., 2.]))
    for operation in (f.derivative_at, f.differential, f.value_and_derivative, f.grad, f.value_and_grad):
        with pytest.raises(NotImplementedError):
            operation(x)
    with pytest.raises(NotImplementedError):
        f.vgrad(X.stacked(2).element(np.stack((x.value, x.value))))


@pytest.mark.regression("conjugate-prox-cancellation")
@pytest.mark.covers("Functional.conjugate_prox")
@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_direct_conjugates_preserve_unit_results(backend):
    X = space(backend, level="none")
    magnitude, weight = (3e38, 1e-20) if backend == "jax" else (1.6e308, 1e-200)
    x = X.element(X.ctx.asarray([magnitude, -magnitude, 0.]))
    t = X.ctx.asarray(magnitude)
    square = sc.SquaredL2NormFunctional(X, check_level="none")
    weighted_l1 = 3.0 * sc.L1NormFunctional(X, check_level="none") + 2.
    indicator = sc.IndicatorFunctional(sc.NonnegativeOrthant(X), check_level="none")

    def evaluate(p, step, alpha):
        scaled = sc.ScaledFunctional(alpha, square, check_level="none")
        return (square.conjugate_prox(p, step), weighted_l1.conjugate_prox(p, 1.),
                indicator.conjugate_prox(p, step), scaled.conjugate_prox(p, step))

    runs = [evaluate]
    if backend == "jax":
        import jax
        runs.append(jax.jit(evaluate))
    if backend == "torch":
        import torch
        runs.append(torch.compile(evaluate, fullgraph=True))
    for run in runs:
        quadratic, clipped, polar, small = run(x, t, X.ctx.asarray(weight))
        np.testing.assert_allclose(array(X, quadratic), [1., -1., 0.], atol=2e-6)
        np.testing.assert_allclose(array(X, clipped), [1.5, -.6, 0.], atol=2e-6)
        np.testing.assert_allclose(array(X, polar), [0., -magnitude, 0.], atol=2e-6)
        np.testing.assert_allclose(array(X, small), [weight, -weight, 0.], atol=0, rtol=2e-6)


@pytest.mark.regression("conjugate-prox-cancellation")
def test_builtin_conjugates_allow_subnormal_step_and_large_quadratic_scale():
    X = space()
    x = X.ctx.asarray([2., -3., .5])
    t = 1e-309
    square = sc.SquaredL2NormFunctional(X)
    cases = (
        (square, x),
        (sc.L1NormFunctional(X), np.clip(x, -1/np.array([2., 5., 3.]), 1/np.array([2., 5., 3.]))),
        (sc.ConstantFunctional(X, 2.), np.zeros_like(x)),
        (sc.IndicatorFunctional(sc.NonnegativeOrthant(X)), np.minimum(x, 0.)),
    )
    p = X.element(x)
    for functional, expected in cases:
        np.testing.assert_allclose(functional.conjugate_prox(p, t).value, expected)
    np.testing.assert_allclose((1e308*square).conjugate_prox(p, 1e308).value, x / 2)
    wide = X.element(X.ctx.asarray([1e200, -1e200, 0.]))
    expected = [1e-200, -1e-200, 0.]
    np.testing.assert_allclose((1e-200*square).conjugate_prox(wide, 1e200).value,
                               expected, atol=0, rtol=1e-14)


@pytest.mark.regression("conjugate-prox-cancellation")
def test_specialized_primal_override_keeps_its_moreau_dual():
    class TwiceSquared(sc.SquaredL2NormFunctional):
        def _value_core(self, x):
            return self.domain._real_inner_core(x, x)

        def _grad_core(self, x):
            return self.domain._scale_core(2, x)

    # A user registration changes this subclass's prox without changing the parent rule.
    register("prox", TwiceSquared, object, lambda f, geometry, x, step: f.domain._scale_core(1/(1+2*step), x))
    X = space()
    f = TwiceSquared(X)
    x = X.element(X.ctx.asarray([.5, -2., 3.]))
    np.testing.assert_allclose(f.conjugate_prox(x, .7).value, 2*x.value/(2+.7))
    np.testing.assert_allclose((2*f+1).conjugate_prox(x, .7).value, 4*x.value/(4+.7))

    class PublicProx(sc.SquaredL2NormFunctional):
        _value_core = TwiceSquared._value_core
        _grad_core = TwiceSquared._grad_core

        def prox(self, x, step):
            return self.domain._scale_core(1/(1+2*step), x)

    overridden = PublicProx(X)
    np.testing.assert_allclose(overridden.conjugate_prox(x, .7).value, 2*x.value/(2+.7))
    with pytest.raises(sc.CapabilityError, match="reciprocal step"):
        overridden.conjugate_prox(x, 1e-309)


@pytest.mark.regression("conjugate-prox-cancellation")
@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_complex_conjugate_projects_radially_without_overflow(backend):
    if backend == "jax":
        jax = pytest.importorskip("jax")
        ctx = sc.Context(sc.JaxOps(), np.complex64)
        compile_fn = jax.jit
        component = 3e38
    elif backend == "torch":
        torch = pytest.importorskip("torch")
        ctx = sc.Context(sc.TorchOps(), torch.complex128)
        def compile_fn(fn):
            return torch.compile(fn, fullgraph=True)
        component = 1.6e308
    else:
        ctx = sc.Context(sc.NumpyOps(), np.complex128)
        compile_fn = None
        component = 1.6e308
    X = sc.DenseCoordinateSpace((3,), ctx, check_level="none")
    disk = sc.L1NormFunctional(X, check_level="none")
    p = X.element(ctx.asarray([complex(component, component), .125-.25j, 0.j]))
    expected = [(1+1j)/np.sqrt(2), .125-.25j, 0.]
    def project(z):
        return disk.conjugate_prox(z, .5)
    with np.errstate(over="raise", invalid="raise"):
        np.testing.assert_allclose(array(X, project(p)), expected, atol=2e-6)
        if compile_fn is not None:
            np.testing.assert_allclose(array(X, compile_fn(project)(p)), expected, atol=2e-6)


@pytest.mark.regression("constant-prox-trace-check")
@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_constant_proxes_share_metadata_only_under_cheap_trace_checks(backend):
    X = space(backend, level="cheap")
    if backend == "jax":
        import jax
        compile_fn = jax.jit
    else:
        import torch
        def compile_fn(fn):
            return torch.compile(fn, fullgraph=True)

    def both(x, offset):
        f = sc.ConstantFunctional(X, offset, check_level="cheap")
        return f.prox(x, .3), f.conjugate_prox(x, .3)

    previous = sc.get_traced_check_level()
    try:
        sc.set_traced_check_level("cheap")
        value = X.element(X.ctx.asarray([1., 2., 3.]))
        primal, dual = compile_fn(both)(value, X.ctx.asarray(2.))
        np.testing.assert_allclose(array(X, primal), [1., 2., 3.])
        np.testing.assert_array_equal(array(X, dual), [0., 0., 0.])
    finally:
        sc.set_traced_check_level(previous)


@pytest.mark.parametrize("level, expected_checks", [("none", 0), ("cheap", 1), ("standard", 1),
                                                   ("strict", 1)])
def test_prox_checks_domain_membership_only_at_public_boundary(monkeypatch, level, expected_checks):
    X = space(weighted=False, level="standard")
    x = X.element(X.ctx.asarray([1., -2., 3.]))

    class Box(sc.Set):
        _fields = ("ambient", "check_level")
        is_convex = True

        def _project_core(self, value):
            return self.ops.clip(value, -1., 1.)

    funcs = [
        sc.SquaredL2NormFunctional(X, check_level=level),
        3.*sc.L1NormFunctional(X, check_level=level) + 2.,
        sc.IndicatorFunctional(sc.NonnegativeOrthant(X, check_level=level)),
        sc.IndicatorFunctional(Box(X, check_level=level)),
    ]
    checks = []
    original = type(X)._check_member

    def count(self, value):
        checks.append(value)
        return original(self, value)

    monkeypatch.setattr(type(X), "_check_member", count)
    for functional in funcs:
        for call in (functional.prox, functional.conjugate_prox):
            checks.clear()
            out = call(x, .5)
            # The Moreau fallback must check a third-party result before it can broadcast.
            custom_dual = functional is funcs[-1] and call == functional.conjugate_prox
            assert len(checks) == expected_checks + int(bool(expected_checks) and custom_dual)
            if expected_checks:
                # Ownership replaces an input value check. The output must still be checked.
                assert checks[-1] is out.value
                with pytest.raises(sc.SpaceValidationError):
                    call(x.value, .5)
                with pytest.raises(sc.SpaceValidationError):
                    call(space(weighted=True).zeros(), .5)


def test_composed_prox_keeps_malformed_output_checks():
    class BadProjection(sc.Set):
        _fields = ("ambient", "check_level")
        is_convex = True

        def _project_core(self, x):
            return x[:1]

    X = space(weighted=False)
    f = 2.*sc.IndicatorFunctional(BadProjection(X)) + 1.
    for call in (f.prox, f.conjugate_prox):
        with pytest.raises((TypeError, ValueError), match="shape"):
            call(X.element(X.ctx.asarray([1., 1., 1.])), .5)


@pytest.mark.regression("optimize-soft-threshold-import")
def test_soft_threshold_kernel_used_by_spacecore_optimize():
    from spacecore.functional._prox import _soft_threshold

    X = space(weighted=False)
    x = X.ctx.asarray([-2., .25, 3.])
    np.testing.assert_allclose(_soft_threshold(X.ops, x, .5), [-1.5, 0., 2.5])


@pytest.mark.regression("torch-tensor-functional-scaling")
@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_array_weight_zero_and_positive_at_extended_values(backend):
    X = space(backend, weighted=False, level="standard")
    indicator = sc.IndicatorFunctional(sc.NonnegativeOrthant(X))
    x = X.element(X.ctx.asarray([1., -2., .25]))

    def evaluate(p, w):
        F = sc.ScaledFunctional(w, indicator)
        return F(p), F.prox(p, .5), F.conjugate_prox(p, .5)

    runs = [evaluate]
    if backend == "jax":
        import jax
        runs.append(jax.jit(evaluate))
    elif backend == "torch":
        import torch
        runs.append(torch.compile(evaluate, fullgraph=True))
    for run in runs:
        for weight in (0., .7):
            value, primal, dual = run(x, X.ctx.asarray(weight))
            if weight == 0:
                assert float(value) == 0.
                np.testing.assert_allclose(array(X, primal), [1., -2., .25])
                np.testing.assert_array_equal(array(X, dual), [0., 0., 0.])
            else:
                assert np.isposinf(float(value))
                np.testing.assert_allclose(array(X, primal), [1., 0., .25])
                np.testing.assert_allclose(array(X, dual), [0., -2., 0.])


@pytest.mark.regression("torch-tensor-functional-scaling")
@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_scaled_value_preserves_weight_derivative_at_zero_and_one(backend):
    X = space(backend, weighted=False, level="none")
    square = sc.SquaredL2NormFunctional(X, check_level="none")
    x = X.element(X.ctx.asarray([1., -2., 0.]))

    def value(w, p):
        return sc.ScaledFunctional(w, square, check_level="none")(p)

    if backend == "jax":
        import jax
        differentiate = jax.grad(value)
        runs = [differentiate, jax.jit(differentiate)]
        for run in runs:
            for weight in (0., 1., 3.):
                np.testing.assert_allclose(to_numpy(run(X.ctx.asarray(weight), x)), 2.5)
    else:
        import torch
        for run in (value, torch.compile(value, fullgraph=True)):
            for weight in (0., 1., 3.):
                w = X.ctx.asarray(weight).requires_grad_()
                derivative, = torch.autograd.grad(run(w, x), w)
                np.testing.assert_allclose(to_numpy(derivative), 2.5)


@pytest.mark.regression("torch-tensor-functional-scaling")
def test_compiled_prox_weight_and_step_may_be_views_of_the_input():
    torch = pytest.importorskip("torch")
    X = space("torch", weighted=False, level="none")
    indicator = sc.IndicatorFunctional(sc.NonnegativeOrthant(X), check_level="none")
    square = sc.SquaredL2NormFunctional(X, check_level="none")

    def evaluate(x):
        weight, step = x.value[0], x.value[2]
        F = weight * indicator
        return F.prox(x, step), F.conjugate_prox(x, step), (weight * square).conjugate_prox(x, step)

    run = torch.compile(evaluate, fullgraph=True)
    for weight in (0., .5):
        v = np.array([weight, -2., .75])
        primal, dual, quadratic = run(X.element(X.ctx.asarray(v)))
        np.testing.assert_allclose(array(X, primal), v if weight == 0 else np.maximum(v, 0))
        np.testing.assert_allclose(array(X, dual), np.zeros_like(v) if weight == 0 else np.minimum(v, 0))
        np.testing.assert_allclose(array(X, quadratic), v * weight/(weight + v[2]))


@pytest.mark.regression("custom-set-member-checks")
def test_custom_set_checks_core_inputs_and_results():
    class Box(sc.Set):
        _fields = ("ambient", "check_level")
        is_convex = True

        def _contains_core(self, x):
            return self.ops.xp.all(self.ops.abs(x) <= 1)

        def _project_core(self, x):
            return self.ops.clip(x, -1, 1)

    class ShortProjection(sc.Set):
        _fields = ("ambient", "check_level")

        def _project_core(self, x):
            return x[:1]

    X = space(weighted=False)
    C = Box(X)
    x = X.element(X.ctx.asarray([2., -.5, -3.]))
    np.testing.assert_array_equal(C.project(x).value, [1., -.5, -1.])
    assert not C.contains(x)
    with pytest.raises(sc.SpaceValidationError, match="shape"):
        X.element(x.value[:1])
    for method in (C.contains, C.project):
        with pytest.raises(sc.SpaceValidationError):
            method(x.value)
        with pytest.raises(sc.SpaceValidationError):
            method(space(weighted=True).zeros())
    with pytest.raises(sc.SpaceValidationError, match="shape"):
        ShortProjection(X).project(x)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_custom_set_cores_in_compiled_indicator(backend):
    class CoreBox(sc.Set):
        _fields = ("ambient", "check_level")
        is_convex = True

        def _contains_core(self, x):
            return self.ops.xp.all(self.ops.abs(x) <= 1)

        def _project_core(self, x):
            return self.ops.clip(x, -1, 1)

    X = space(backend, weighted=False, level="none")
    obj = sc.IndicatorFunctional(CoreBox(X))
    if backend == "jax":
        compile_ = pytest.importorskip("jax").jit
    else:
        torch = pytest.importorskip("torch")
        def compile_(f):
            return torch.compile(f, fullgraph=True)

    def run(x):
        z = obj.prox(x, .5)
        return z, obj(z), obj(x)

    x = X.element(X.ctx.asarray([2., -.5, -3.]))
    z, inside, outside = compile_(run)(x)
    np.testing.assert_array_equal(array(X, z), [1., -.5, -1.])
    assert float(inside) == 0 and np.isposinf(float(outside))


def test_coordinate_l1_requires_explicit_entries(numpy_complex_ctx):
    H = sc.HermitianSpace(2, ctx=numpy_complex_ctx)
    x = H.element((H.ctx.asarray([[1], [1j]]), np.array([3.])))
    f = sc.L1NormFunctional(H)
    for call in (f.value, f.grad, lambda z: f.prox(z, .5), lambda z: f.conjugate_prox(z, .5)):
        with pytest.raises(sc.CapabilityError, match="densify"):
            call(x)
    np.testing.assert_allclose(f(H.densify(x)), 12.)
