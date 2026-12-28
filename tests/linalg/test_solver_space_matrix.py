"""All five solvers on two known eigenspaces, including structured and opaque elements."""
from __future__ import annotations

import numpy as np
import pytest

import spacecore as sc
from tests._helpers import (
    has_jax, has_torch, jax_complex_dtype, jax_real_dtype, to_numpy, torch_complex_dtype, torch_real_dtype,
)
from tests.linalg._helpers import backend_params, make_ctx
from tests.linalg.test_native_krylov import Pair, PairSpace

SOLVERS = ("cg", "lsqr", "lanczos_smallest", "power_iteration", "expm_multiply")
SPACES = ("euclidean", "weighted", "complex", "hermitian", "tree", "stacked", "native")


def _problem(kind, ctx):
    """Return A = I + 2 vv*, the input u+v and physical coordinates of the unit u,v."""
    dense = sc.DenseCoordinateSpace
    if kind == "tree":
        space = sc.TreeSpace.from_template({"left": 0, "right": (0,)},
                                           (dense((1,), ctx), dense((1,), ctx)))
        def pack(a, b):
            return {"left": ctx.asarray([a]), "right": (ctx.asarray([b]),)}
        def coords(x):
            return np.concatenate([to_numpy(x["left"]), to_numpy(x["right"][0])])
    elif kind == "native":
        space = PairSpace(ctx)
        def pack(a, b):
            # PairGeometry weights the scalar head by two.
            return Pair(ctx.asarray(a / np.sqrt(2)), ctx.asarray([b, 0]))
        def coords(x):
            return np.r_[to_numpy(x.head).item(), to_numpy(x.tail)]
    elif kind == "hermitian":
        space = sc.HermitianSpace(2, ctx=ctx)
        def pack(a, b):
            return ctx.asarray([[a, 1j*b/np.sqrt(2)], [-1j*b/np.sqrt(2), 0]])
        coords = to_numpy
    elif kind == "stacked":
        space = sc.StackedSpace(dense((1,), ctx), 2)
        def pack(a, b):
            return ctx.asarray([[a], [b]])
        coords = to_numpy
    else:
        metric = sc.WeightedInnerProduct(ctx.asarray([4, 1])) if kind == "weighted" else None
        space = dense((2,), ctx, geometry=metric)
        def pack(a, b):
            return ctx.asarray([a / 2 if kind == "weighted" else a, 1j*b if kind == "complex" else b])
        coords = to_numpy

    level = 1 / np.sqrt(2)
    u, v, rhs = pack(level, level), pack(level, -level), pack(2 * level, 0)
    product = space._real_inner_core if kind == "hermitian" else space._inner_core

    def action(x):
        return space._axpy_core(2 * product(v, x), v, x)

    A = sc.MatrixFreeLinOp(action, action, space, space, ctx, euclidean_adjoint=False)
    return A, rhs, coords(u), coords(v), coords


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("kind", SPACES)
@pytest.mark.parametrize("backend_name,dtype,compiled", [
    *(pytest.param(*p.values, False, id=p.id, marks=p.marks) for p in backend_params()),
    pytest.param("jax", jax_real_dtype(), True, id="jax-jit",
                 marks=pytest.mark.skipif(not has_jax(), reason="jax is not installed")),
    pytest.param("torch", torch_real_dtype(), True, id="torch-compile",
                 marks=pytest.mark.skipif(not has_torch(), reason="torch is not installed")),
])
def test_solver_space_contract(backend_name, dtype, compiled, kind, solver):
    if kind in ("complex", "hermitian"):
        dtype = {"jax": jax_complex_dtype(), "torch": torch_complex_dtype()}.get(backend_name, np.complex128)
    ctx = make_ctx(backend_name, dtype)
    A, rhs, u, v, coords = _problem(kind, ctx)
    calls = {
        "cg": lambda x: sc.cg(A, x, maxiter=4, check_every=1, tol=2e-6),
        "lsqr": lambda x: sc.lsqr(A, x, maxiter=4, check_every=1, tol=8e-6),
        "lanczos_smallest": lambda x: sc.lanczos_smallest(A, x, max_iter=2, check_every=1, tol=2e-6),
        "power_iteration": lambda x: sc.power_iteration(A, x0=x, maxiter=25, tol=2e-6),
        "expm_multiply": lambda x: sc.expm_multiply(A, x, t=-0.25, max_iter=2, tol=2e-6),
    }
    solve = calls[solver]
    if compiled and backend_name == "jax":
        import jax
        solve = jax.jit(solve)
    if compiled and backend_name == "torch":
        import torch
        # Each case captures a different geometry. Avoid exhausting Dynamo's per-code cache.
        torch.compiler.reset()
        solve = torch.compile(solve, fullgraph=True)

    result = solve(A.domain.element(rhs))
    assert result.x.space == A.domain
    actual = coords(A.domain._unwrap(result.x))
    assert actual.shape == u.shape and actual.dtype == u.dtype
    assert bool(to_numpy(result.converged))
    assert float(to_numpy(result.residual_norm)) < 3e-5
    if solver in ("cg", "lsqr"):
        np.testing.assert_allclose(actual, u + v/3, atol=2e-5, rtol=2e-5)
        if solver == "lsqr":
            assert float(to_numpy(result.normal_residual_norm)) < 3e-5
    elif solver == "expm_multiply":
        np.testing.assert_allclose(actual, np.exp(-.25)*u + np.exp(-.75)*v, atol=2e-5, rtol=2e-5)
    else:
        expected, value = (u, 1.) if solver == "lanczos_smallest" else (v, 3.)
        np.testing.assert_allclose(to_numpy(result.eigenvalue), value, atol=2e-5)
        # Eigenvectors have arbitrary phase. Compare coordinates after aligning a nonzero entry.
        pivot = np.argmax(np.abs(expected))
        phase = (actual.flat[pivot] / expected.flat[pivot])
        np.testing.assert_allclose(actual, expected * phase / abs(phase), atol=2e-5, rtol=2e-5)


def _run(solver, A, x, **kwargs):
    if solver == "power_iteration":
        return sc.power_iteration(A, x0=x, **kwargs)
    return getattr(sc, solver)(A, x, **kwargs)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("invalid", ("ownership", "operator", "count", "noninteger"))
def test_rejects_invalid_solver_input(solver, invalid):
    ctx = make_ctx(check_level="standard")
    space = sc.DenseCoordinateSpace((2,), ctx)
    A, x = sc.IdentityLinOp(space), space.element(ctx.asarray([1., 2.]))
    if invalid == "operator":
        with pytest.raises(TypeError, match="LinOp"):
            _run(solver, object(), x)
    elif invalid in ("count", "noninteger"):
        name = "max_iter" if solver in ("lanczos_smallest", "expm_multiply") else "maxiter"
        value, error = (-1, ValueError) if invalid == "count" else (1.5, TypeError)
        with pytest.raises(error, match=name if invalid == "count" else "integer"):
            _run(solver, A, x, **{name: value})
    else:
        # Keep shape/dtype/backend checks at construction and reject raw solver inputs independently.
        with pytest.raises(sc.SpaceValidationError):
            _run(solver, A, x.value)
        other = sc.DenseCoordinateSpace((2,), ctx, geometry=sc.WeightedInnerProduct(ctx.asarray([2., 3.])))
        with pytest.raises(sc.SpaceValidationError):
            _run(solver, A, other.element(x.value))


@pytest.mark.parametrize("invalid", ("shape", "dtype", "backend"))
def test_invalid_solver_data_rejected_at_construction(invalid):
    ctx = make_ctx(check_level="standard")
    space = sc.DenseCoordinateSpace((2,), ctx)
    if invalid == "shape":
        x = np.ones(3)
    elif invalid == "dtype":
        x = np.ones(2, dtype=np.int32)
    else:
        torch = pytest.importorskip("torch")
        x = torch.ones(2, dtype=torch.float64)
    with pytest.raises(sc.SpaceValidationError, match="(?i)" + ("backend|numpy" if invalid == "backend" else invalid)):
        space.element(x)


@pytest.mark.parametrize("solver", ("cg", "lanczos_smallest", "power_iteration", "expm_multiply"))
@pytest.mark.parametrize("invalid", ("rectangular", "nonhermitian"))
def test_solver_rejects_incompatible_operator(solver, invalid):
    ctx = make_ctx(check_level="standard")
    X = sc.DenseCoordinateSpace((2,), ctx)
    entries = [[1., 2.], [0., 1.]]
    if invalid == "rectangular":
        entries.append([0., 0.])
    A = sc.DenseLinOp(ctx.asarray(entries), X)
    with pytest.raises(ValueError, match="square|Hermitian"):
        _run(solver, A, X.element(ctx.asarray([1., 2.])))


@pytest.mark.parametrize("solver", ("cg", "lsqr", "lanczos_smallest"))
@pytest.mark.parametrize("interval,error", [(0, ValueError), (2.5, TypeError)])
def test_rejects_invalid_check_interval(solver, interval, error):
    ctx = make_ctx(check_level="standard")
    X = sc.DenseCoordinateSpace((2,), ctx)
    with pytest.raises(error, match="positive|integer"):
        _run(solver, sc.IdentityLinOp(X), X.element(ctx.asarray([1., 2.])), check_every=interval)


def test_lsqr_mode_and_cg_preconditioner_errors():
    ctx = make_ctx(check_level="standard")
    X = sc.DenseCoordinateSpace((2,), ctx)
    A, x = sc.IdentityLinOp(X), ctx.asarray([1., 2.])
    with pytest.raises(ValueError, match="residual_mode"):
        sc.lsqr(A, X.element(x), residual_mode="unrecognized")
    wrong = sc.IdentityLinOp(sc.DenseCoordinateSpace((3,), ctx))
    with pytest.raises(ValueError, match="preconditioner"):
        sc.cg(A, X.element(x), preconditioner=wrong)
