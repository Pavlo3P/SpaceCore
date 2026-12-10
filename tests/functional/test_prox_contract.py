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
    return np.asarray(to_numpy(value))


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("weighted", [False, True])
def test_proximal_kkt_and_hilbert_conjugate(backend, weighted):
    X = space(backend, weighted)
    x = X.ctx.asarray([-2., .05, 3.])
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
    x = X.ctx.asarray([-2., .5, 3.])
    z = f.prox(x, .4)
    np.testing.assert_allclose(array(X, z), [0, .5, 3])
    assert bool(C.contains(z))
    assert float(f(z)) == 0
    assert np.isinf(float(f(x)))
    np.testing.assert_allclose(array(X, f.conjugate_prox(x, .4)), [-2, 0, 0], atol=1e-6)
    # Projection variational inequality over independent feasible points.
    rng = np.random.default_rng(2)
    for y in rng.uniform(0, 4, size=(10, 3)):
        assert float(X.inner(X.axpy(-1, z, x), X.axpy(-1, z, X.ctx.asarray(y)))) <= 1e-6
    converted = f.convert(sc.Context(sc.NumpyOps(), np.float64))
    assert float(converted(converted.domain.ctx.asarray([1., 2., 3.]))) == 0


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
    for operation in (Y.riesz, Y.riesz_inverse):
        with pytest.raises(sc.CapabilityError, match="riesz"):
            operation(x)
    with pytest.raises(sc.CapabilityError):
        sc.L1NormFunctional(Y).prox(x, 1.)
    with pytest.raises(sc.CapabilityError):
        sc.NonnegativeOrthant(Y)
    # The squared *space* norm has a prox even for a full metric.
    np.testing.assert_allclose(sc.SquaredL2NormFunctional(Y).prox(x, 1.), x / 2)


def test_rule_specificity_and_missing_native_initialization():
    class Custom(sc.SquaredL2NormFunctional):
        pass

    X = space()
    register("prox", Custom, object, lambda f, g, x, t: f.domain.scale(1/(1+t), x))
    register("prox", Custom, sc.WeightedInnerProduct,
             lambda f, g, x, t: f.domain.scale(1/(1+t), x))
    np.testing.assert_allclose(Custom(X).prox(X.ctx.asarray([1., 2., 3.]), 1.), [.5, 1, 1.5])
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
    x = X.ctx.asarray([-2., .1, 3.])

    def run(x, t):
        return f.prox(x, t), f.conjugate_prox(x, t), g.prox(x, t)

    for step in (.2, .7):
        eager = run(x, step)
        compiled = jax.jit(run)(x, X.ctx.asarray(step))
        for a, b in zip(eager, compiled):
            np.testing.assert_allclose(a, b, atol=1e-6)
    # Geometry and indicator survive being passed as compiled arguments too.
    out = jax.jit(lambda indicator, x, t: indicator.prox(x, t))(g, x, X.ctx.asarray(.3))
    np.testing.assert_allclose(out, [0, .1, 3], atol=1e-6)


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.covers("L1NormFunctional")
def test_complex_l1_uses_real_metric_weights(backend):
    base = space(backend)
    dtype = base.ops.complex_dtype(base.dtype)
    ctx = sc.Context(base.ops, dtype)
    X = sc.DenseCoordinateSpace((3,), ctx,
                               geometry=sc.WeightedInnerProduct(ctx.asarray([2., 5., 3.])))
    x = ctx.asarray([3+4j, 0j, -1+2j])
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
        def contains(self, x):
            return None

    indicator = sc.IndicatorFunctional(ProjectionOnly(X))
    np.testing.assert_allclose(indicator.prox(X.zeros(), 1.), X.zeros())
    with pytest.raises(sc.CapabilityError, match="membership"):
        indicator(X.zeros())


@pytest.mark.regression("stacked-weighted-prox")
@pytest.mark.covers("LpNormFunctional.prox")
def test_stacked_l1_prox_uses_per_copy_weights():
    X = space()
    S = X.stacked(2)
    x = np.array([[1., -2., 3.], [-1., 0., 2.]])
    expected = np.sign(x) * np.maximum(np.abs(x) - 1. / np.array([2., 5., 3.]), 0.)
    np.testing.assert_allclose(sc.L1NormFunctional(S).prox(x, 1.), expected)


@pytest.mark.regression("tree-coordinate-norm")
@pytest.mark.covers("LpNormFunctional.__call__", "LpNormFunctional.grad", "LpNormFunctional.vvalue")
def test_tree_norm_gradient_and_prox_match_flat_coordinates():
    X = space()
    T = sc.TreeSpace({"pair": (0, 0)}, (X, X))
    x = {"pair": (np.array([1., 2., -3.]), np.array([-1., 3., 4.]))}
    f = sc.L1NormFunctional(T)
    coords = T.flatten(x)
    w = np.tile([2., 5., 3.], 2)
    np.testing.assert_allclose(f(x), np.linalg.norm(coords, ord=1))
    np.testing.assert_allclose(T.flatten(f.grad(x)), np.sign(coords) / w)
    np.testing.assert_allclose(T.flatten(f.prox(x, .5)), np.sign(coords) * (np.abs(coords) - .5 / w))
    xs = {"pair": tuple(np.stack([v, -2*v]) for v in x["pair"])}
    np.testing.assert_allclose(f.vvalue(xs), f(x) * np.array([1., 2.]))


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("level", [
    "none",
    pytest.param("standard", marks=pytest.mark.regression("jax-prox-step")),
])
def test_dynamic_step_with_cheap_trace_checks(backend, level):
    X = space(backend, weighted=False, level=level)
    f = sc.L1NormFunctional(X, check_level=level)
    x = X.ctx.asarray([-2., .25, 3.])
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
    x = ctx.asarray([-4., 2.])
    class UnprojectedSet(sc.Set):
        _fields = ("ambient", "check_level")

    base = UnprojectedSet(X)
    assert base.contains(x) is None
    with pytest.raises(sc.CapabilityError, match="projection"):
        base.project(x)
    C = sc.NonnegativeOrthant(X)
    assert not C.contains(x) and C.contains(ctx.asarray([0., 3.]))
    np.testing.assert_array_equal(C.project(x), [0., 2.])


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
    np.testing.assert_allclose(converted.project(target.asarray([-2., 3.])), [0., 3.])
    f = sc.IndicatorFunctional(C)
    assert {f: "indicator"}[f] == "indicator"


@pytest.mark.covers("IndicatorFunctional.derivative_at", "IndicatorFunctional.differential",
                   "IndicatorFunctional.value_and_derivative", "IndicatorFunctional.grad",
                   "IndicatorFunctional.vgrad", "IndicatorFunctional.value_and_grad")
def test_indicator_reports_its_missing_derivative_capability():
    ctx = sc.Context(sc.NumpyOps(), np.float64)
    X = sc.DenseCoordinateSpace((2,), ctx)
    f = sc.IndicatorFunctional(sc.NonnegativeOrthant(X))
    x = ctx.asarray([1., 2.])
    for operation in (f.derivative_at, f.differential, f.value_and_derivative, f.grad, f.value_and_grad):
        with pytest.raises(NotImplementedError):
            operation(x)
    with pytest.raises(NotImplementedError):
        f.vgrad(np.stack((x, x)))
