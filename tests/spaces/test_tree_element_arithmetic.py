"""Bound tree elements support paper-style arithmetic, and space maps keep them bound."""
import numpy as np
import pytest

import spacecore as sc


def _setup(ctx):
    X = sc.DenseCoordinateSpace((3,), ctx)
    T = sc.TreeSpace({"u": 0, "v": 0}, (X, X))
    e = T.element({"u": ctx.asarray([1.0, -2.0, 3.0]), "v": ctx.asarray([0.5, 0.0, -1.0])})
    return T, e


def _leaves(e):
    assert isinstance(e, sc.TreeElement)
    return np.concatenate([np.asarray(leaf) for leaf in e.leaves])


@pytest.mark.covers("TreeElement.__getitem__", "TreeElement.__truediv__",
                   "TreeElement.__add__", "TreeElement.__radd__", "TreeElement.__sub__",
                   "TreeElement.__rsub__", "TreeElement.__neg__", "TreeElement.__mul__",
                   "TreeElement.__rmul__")
def test_arithmetic_matches_leafwise_numpy():
    ctx = sc.Context(sc.NumpyOps(), np.float64)
    T, e = _setup(ctx)
    ref = _leaves(e)
    np.testing.assert_allclose(_leaves(e + e), 2 * ref)
    np.testing.assert_allclose(_leaves(e * .25), .25 * ref)
    np.testing.assert_allclose(_leaves(0 - e), -ref)
    assert 0 + e is e
    np.testing.assert_allclose(_leaves(e - 0.5 * e), 0.5 * ref)
    np.testing.assert_allclose(_leaves(e / 4), ref / 4)
    np.testing.assert_allclose(_leaves(-e), -ref)
    np.testing.assert_allclose(e["u"], [1.0, -2.0, 3.0])


@pytest.mark.covers("TreeElement.__matmul__", "TreeElement.__rmatmul__")
def test_tree_matmul_defers_when_no_composition_rule_exists():
    _, e = _setup(sc.Context(sc.NumpyOps(), np.float64))
    other = object()
    assert e.__matmul__(other) is NotImplemented
    assert e.__rmatmul__(other) is NotImplemented
    with pytest.raises(TypeError):
        e @ other
    with pytest.raises(TypeError):
        other @ e


def test_space_maps_keep_binding_and_plain_trees_stay_plain():
    ctx = sc.Context(sc.NumpyOps(), np.float64)
    T, e = _setup(ctx)
    A = 2.0 * sc.IdentityLinOp(T)
    f = sc.L1NormFunctional(T)
    out = A.H(A(e))  # ChatGPT's block identity: bound space and named keys survive
    assert out.space == T and set(out.value) == {"u", "v"}
    np.testing.assert_allclose(_leaves(out), 4 * _leaves(e))
    for result in (f.prox(e, 0.5), f.conjugate_prox(e, 0.5), f.grad(e), T.add(e, e)):
        assert isinstance(result, sc.TreeElement)
    assert isinstance(f.prox(e.value, 0.5), dict)


def test_mismatched_tree_spaces_do_not_combine():
    ctx = sc.Context(sc.NumpyOps(), np.float64)
    _, e = _setup(ctx)
    X = sc.DenseCoordinateSpace((3,), ctx)
    other = sc.TreeSpace({"p": 0, "q": 0}, (X, X)).element({"p": ctx.asarray([1.0, 0, 0]), "q": ctx.asarray([0.0, 0, 0])})
    with pytest.raises(TypeError):
        e + other


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_pdhg_style_step_compiles(backend):
    from tests.test_compile import _backend

    ctx, compile_ = _backend(backend)
    T, e = _setup(ctx)
    f = sc.L1NormFunctional(T)
    A = sc.IdentityLinOp(T)

    def step(x, p):
        x_new = f.prox(x - 0.5 * A.H(p), 0.5)
        return x_new, (p + 0.5 * A(2 * x_new - x)) / 2

    (x_eager, p_eager), (x_jit, p_jit) = step(e, e), compile_(step)(e, e)
    np.testing.assert_allclose(_leaves(x_jit), _leaves(x_eager), rtol=1e-6)
    np.testing.assert_allclose(_leaves(p_jit), _leaves(p_eager), rtol=1e-6)


@pytest.mark.regression("tree-mixed-result-binding")
def test_mixed_bound_and_plain_operands_stay_bound():
    ctx = sc.Context(sc.NumpyOps(), np.float64)
    T, e = _setup(ctx)
    assert isinstance(T.axpy(-0.5, e.value, e), sc.TreeElement)
    assert isinstance(T.add(e.value, e), sc.TreeElement)
