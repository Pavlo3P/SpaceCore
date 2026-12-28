"""``Mapping`` owns the lazy algebra: same-family and cross-family rules, and derived forms."""
from __future__ import annotations

import numpy as np
import pytest

import spacecore as sc
from spacecore.mapping import Mapping, Scalar, register


@pytest.fixture
def ops():
    ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
    X = sc.DenseCoordinateSpace((3,), ctx)
    A = sc.DenseLinOp(ctx.asarray(np.arange(9.0).reshape(3, 3)), X, X, ctx)
    B = sc.DenseLinOp(ctx.asarray(np.eye(3)), X, X, ctx)
    return ctx, A, B, sc.SquaredL2NormFunctional(X)


def test_both_families_are_mappings(ops):
    _, A, _, F = ops
    assert isinstance(A, Mapping) and isinstance(F, Mapping)


def test_cross_family_rules(ops):
    ctx, A, _, F = ops
    x = A.domain.element(ctx.asarray([1.0, -2.0, 0.5]))
    assert (F @ A) == F.compose(A)
    np.testing.assert_allclose((F @ A)(x), F(A(x)))
    for undefined in (lambda: A + F, lambda: A @ F, lambda: F - A, lambda: F * A):
        with pytest.raises(TypeError):
            undefined()


def test_derived_forms(ops):
    ctx, A, B, F = ops
    x = A.domain.element(ctx.asarray([1.0, -2.0, 0.5]))
    np.testing.assert_allclose((A - B)(x).value, (A(x) - B(x)).value)
    np.testing.assert_allclose((-A)(x).value, (-A(x)).value)
    np.testing.assert_allclose((3.0 - F)(x), 3.0 - F(x))
    assert A + 0 is A and 0 + F is F and sum([A, B]) == A + B


@pytest.mark.regression("numpy-left-coefficient-snapshot")
@pytest.mark.parametrize("initial", [0., 1., 2.])
def test_numpy_left_coefficient_stays_live(ops, initial):
    ctx, A, _, F = ops
    x = A.domain.element(ctx.asarray([1., -2., .5]))
    w = ctx.asarray(initial)
    scaled = w * A, A * w, np.multiply(w, A)
    times, plus, minus = w * F, w + F, w - F
    w[...] = 3.
    for op in scaled:
        np.testing.assert_allclose(op(x).value, w * A(x).value)
    np.testing.assert_allclose([times(x), plus(x), minus(x)], [w * F(x), w + F(x), w - F(x)])


class _Num(Mapping):
    """A toy family: registering one ``add`` and one ``mul`` rule buys the whole algebra."""

    def __init__(self, v):
        super().__init__()
        self.v = v

    domain = codomain = None
    tree_flatten = lambda self: ((self.v,), None)  # noqa: E731
    tree_unflatten = classmethod(lambda cls, aux, children: cls(*children))


register("add", _Num, _Num, lambda a, b: _Num(a.v + b.v))
register("mul", Scalar, _Num, lambda s, a: _Num(s * a.v))


@pytest.mark.covers("Algebraic", "Scalar", "register")
def test_new_family_plugs_in_by_registering_rules():
    a, b = _Num(5.0), _Num(2.0)
    assert (a - b).v == 3.0 and (-a).v == -5.0 and sum([a, b]).v == 7.0
    with pytest.raises(TypeError):
        a * 2.0  # only scalar-on-the-left was registered


def test_rule_lookup_is_most_specific_on_both_operands():
    """A rule for a subclass on one side must not shadow a rule for a subclass on the other."""
    from spacecore.mapping._base import _RULES, _find_rule, _resolve

    class L: ...
    class L2(L): ...
    class R: ...
    class R2(R): ...

    a, b = L2(), R2()
    added = [("matmul", L, R), ("matmul", L2, R), ("matmul", L, R2), ("matmul", L2, R2)]
    try:
        register("matmul", L, R, lambda *_: "generic")
        assert _find_rule("matmul", a, b)() == "generic"  # fallback
        register("matmul", L2, R, lambda *_: "left")
        register("matmul", L, R2, lambda *_: "right")
        with pytest.raises(TypeError, match="Ambiguous"):  # crossed specializations
            _find_rule("matmul", a, b)
        register("matmul", L2, R2, lambda *_: "both")
        assert _find_rule("matmul", a, b)() == "both"  # the intersection resolves it
        assert _find_rule("matmul", a, R())() == "left"
        assert _find_rule("matmul", L(), b)() == "right"
    finally:
        for key in added:
            _RULES.pop(key, None)
        _resolve.cache_clear()


@pytest.mark.covers("ZeroNode", "ZeroNode.__eq__", "ZeroNode.tree_flatten", "ZeroNode.tree_unflatten",
                   "ScaledLinOp.op", "SumLinOp.ops_tuple", "ScaledFunctional.functional",
                   "ScaledNode.scalar", "ScaledLinOp.scalar", "ScaledFunctional.scalar",
                   "ProductFunctional.factors", "same_space_for_algebra")
def test_lazy_nodes_preserve_their_operands_and_space():
    from spacecore.mapping import same_space_for_algebra

    ctx = sc.Context(sc.NumpyOps(), np.float64)
    X, Y = sc.DenseCoordinateSpace((2,), ctx), sc.DenseCoordinateSpace((3,), ctx)
    identity = sc.IdentityLinOp(X)
    scaled = sc.ScaledLinOp(2, identity)
    assert scaled.op is identity and sc.SumLinOp((identity, scaled)).ops_tuple == (identity, scaled)
    f = sc.SquaredL2NormFunctional(X)
    scaled_f = sc.ScaledFunctional(3, f)
    assert scaled_f.functional is f
    assert scaled.scalar == 2 and scaled_f.scalar == 3
    assert sc.ProductFunctional(f, scaled_f).factors == (f, scaled_f)
    zero = sc.ZeroLinOp(X, Y)
    children, aux = zero.tree_flatten()
    rebuilt = type(zero).tree_unflatten(aux, children)
    assert children == () and zero == rebuilt and zero != sc.ZeroLinOp(X, X)
    assert same_space_for_algebra(X, sc.DenseCoordinateSpace((2,), ctx))
    assert not same_space_for_algebra(X, Y)
