"""TorchOps-specific tests.

Generic operation conformance lives in :mod:`tests.backend.test_operations`;
this module covers behavior that is *only* meaningful for ``TorchOps``:

* the ``torch`` family identifier and the ``array_api_compat.torch`` xp
  namespace;
* default representation dtype tracking ``torch.get_default_dtype()``;
* native ``torch.vmap`` / ``torch.func.vmap`` integration;
* autograd preservation through SpaceCore ops;
* torch-specific keyword arguments (``device=``, ``layout=``, ``out=``,
  ``requires_grad=``, ``UPLO`` for eigh, ``upper`` for cholesky, ``left``
  for solve);
* torch sparse-tensor format conversion (``coo``, ``csr``, ``csc``);
* ``index_add`` last-write-wins semantics on repeated indices;
* ``__eq__`` / ``__hash__`` / ``__repr__`` of ``TorchOps`` instances.

Skipped wholesale when torch is not importable.
"""
from __future__ import annotations

import inspect

import numpy as np
import pytest

from tests._helpers import has_torch, to_numpy, torch_real_dtype

pytestmark = pytest.mark.skipif(not has_torch(), reason="torch is not installed")


@pytest.fixture
def ops():
    import spacecore as sc

    return sc.TorchOps()


# ---------------------------------------------------------------------------
# Family and capability flags
# ---------------------------------------------------------------------------
@pytest.mark.covers("TorchOps")
def test_torch_ops_family_string(ops):
    assert ops.family == "torch"


def test_torch_ops_allow_sparse_is_true(ops):
    assert ops.allow_sparse is True


def test_torch_ops_has_native_vmap_is_true(ops):
    assert ops.has_native_vmap is True


@pytest.mark.covers("TorchOps.xp")
def test_torch_ops_xp_is_array_api_compat_torch():
    import spacecore as sc

    assert sc.TorchOps().xp.__name__ == "array_api_compat.torch"


# ---------------------------------------------------------------------------
# Dtype defaulting
# ---------------------------------------------------------------------------
def test_torch_ops_default_dtype_follows_torch_default(ops):
    import torch

    assert ops.sanitize_dtype(None) == torch.get_default_dtype()


def test_torch_ops_eps_default(ops):
    import torch

    dt = torch_real_dtype()
    assert ops.eps(dt) == pytest.approx(float(torch.finfo(dt).eps))


# ---------------------------------------------------------------------------
# Equality, hash, repr
# ---------------------------------------------------------------------------
def test_torch_ops_equality_and_hash():
    import spacecore as sc

    a = sc.TorchOps()
    b = sc.TorchOps()
    assert a == b
    assert hash(a) == hash(b)
    assert {a: 1, b: 2} == {a: 2}


def test_torch_ops_repr():
    import spacecore as sc

    assert "TorchOps" in repr(sc.TorchOps())
    assert "family='torch'" in repr(sc.TorchOps())


# ---------------------------------------------------------------------------
# Torch-specific kwargs in the signature (device=, out=, requires_grad=, ...)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "method,required_kwargs",
    [
        ("empty", {"out", "layout", "device", "requires_grad", "pin_memory", "memory_format"}),
        ("zeros", {"out", "layout", "device", "requires_grad"}),
        ("zeros_like", {"layout", "device", "requires_grad", "memory_format"}),
        ("arange", {"out", "layout", "device", "requires_grad"}),
        ("sum", {"out"}),
        ("matmul", {"out"}),
        ("sparse_matmul", {"reduce"}),
        ("eigh", {"UPLO", "out"}),
        ("norm", {"dtype", "out"}),
        ("solve", {"left", "out"}),
        ("svd", {"driver", "out"}),
        ("cholesky", {"upper", "out"}),
        ("where", {"out"}),
        ("concatenate", {"out"}),
    ],
)
def test_torch_ops_exposes_backend_specific_kwargs(method, required_kwargs):
    import spacecore as sc

    params = inspect.signature(getattr(sc.TorchOps, method)).parameters
    assert required_kwargs.issubset(params)


def test_torch_ops_signatures_extend_backendops():
    """Every TorchOps override accepts at least the BackendOps parameters."""
    import spacecore as sc

    for name, base in sc.BackendOps.__dict__.items():
        if name.startswith("_") or isinstance(base, property) or not callable(base):
            continue
        if not hasattr(sc.TorchOps, name):
            continue
        base_params = [p for p in inspect.signature(base).parameters if p != "self"]
        torch_params = inspect.signature(getattr(sc.TorchOps, name)).parameters
        assert set(base_params).issubset(torch_params), (
            f"TorchOps.{name} drops base parameters: "
            f"{set(base_params) - set(torch_params)}"
        )


def test_torch_ops_zeros_device_kwarg_passthrough(ops):
    import torch

    x = ops.zeros((3,), dtype=torch.float32, device="cpu")
    assert x.device.type == "cpu"


def test_torch_ops_zeros_requires_grad_kwarg(ops):
    x = ops.zeros((3,), requires_grad=True)
    assert x.requires_grad is True


# ---------------------------------------------------------------------------
# Autograd preservation
# ---------------------------------------------------------------------------
def test_torch_ops_preserves_autograd(ops):
    import torch

    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = ops.sum(ops.asarray(x) * ops.asarray(x))
    y.backward()
    np.testing.assert_allclose(x.grad.detach().numpy(), np.asarray([2.0, 4.0, 6.0]))


# ---------------------------------------------------------------------------
# Sparse format (COO / CSR / CSC)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fmt,expected_layout_attr", [
    ("coo", "sparse_coo"),
    ("csr", "sparse_csr"),
    ("csc", "sparse_csc"),
])
def test_torch_ops_assparse_format(ops, fmt, expected_layout_attr):
    import torch

    dense_np = np.asarray([[1.0, 0.0], [2.0, 3.0]], dtype=np.float32)
    dense_be = ops.asarray(dense_np)
    sparse = ops.assparse(dense_be, format=fmt)
    assert sparse.layout == getattr(torch, expected_layout_attr)


def test_torch_ops_sparse_matmul_from_scipy_input(ops):
    import scipy.sparse as sps

    dense = np.asarray([[1.0, 0.0], [2.0, 3.0]], dtype=np.float32)
    sparse = ops.assparse(sps.csr_matrix(dense), format="coo")
    x = ops.asarray([4.0, 5.0], dtype=sparse.dtype)
    expected = dense @ to_numpy(x)
    np.testing.assert_allclose(to_numpy(ops.sparse_matmul(sparse, x)), expected)


# ---------------------------------------------------------------------------
# take: torch.take needs int64; NumPy semantics accept any integer dtype.
# ---------------------------------------------------------------------------
@pytest.mark.regression("torch-take-int32")
@pytest.mark.covers("TorchOps.take")
def test_torch_ops_take_accepts_int32_indices(ops):
    import torch
    out = ops.take(ops.asarray(np.arange(4.0)), torch.tensor([1, 2], dtype=torch.int32))
    np.testing.assert_allclose(to_numpy(out), [1.0, 2.0])


@pytest.mark.regression("torch-index-add-repeated")
@pytest.mark.covers("TorchOps.index_add")
def test_torch_ops_index_add_accumulates_under_compile(ops):
    import torch
    f = torch.compile(lambda x, v: ops.index_add(x, torch.tensor([1, 1, 3]), v), fullgraph=True)
    out = f(torch.zeros(5, dtype=torch.float64), torch.tensor([2.0, 3.0, 5.0], dtype=torch.float64))
    np.testing.assert_allclose(to_numpy(out), [0.0, 5.0, 0.0, 5.0, 0.0])


@pytest.mark.regression("torch-kron-strides")
def test_torch_kron_accepts_adjoint_views(ops):
    import torch

    def both(x, eye):
        return ops.kron(x.mH, eye) + ops.kron(eye, x.mH)

    x = torch.tensor([[1, 2j], [-2j, 3]], dtype=torch.complex128, requires_grad=True)
    eye = torch.eye(2, dtype=x.dtype)
    a = to_numpy(x).conj().T
    expected = np.kron(a, np.eye(2)) + np.kron(np.eye(2), a)
    for run in (both, torch.compile(both, fullgraph=True, backend="eager")):
        out = run(x, eye)
        np.testing.assert_array_equal(to_numpy(out), expected)
        grad, = torch.autograd.grad(out.real.sum(), x)
        torch.testing.assert_close(grad, 4 * torch.ones_like(x))


# ---------------------------------------------------------------------------
# Constants and astype(None)
# ---------------------------------------------------------------------------
def test_torch_ops_constants_are_cached(ops):
    assert ops.inf is ops.inf
    assert ops.nan is ops.nan
    assert ops.pi is ops.pi
    assert ops.e is ops.e


def test_torch_ops_astype_none_is_identity(ops):
    x = ops.asarray(np.asarray([1.0, 2.0], dtype=np.float32))
    assert ops.astype(x, None) is x


@pytest.mark.regression("torch-sparse-compressed-transpose")
@pytest.mark.parametrize("layout", ["csr", "csc"])
def test_sparse_linop_accepts_compressed_torch_layouts(layout):
    # torch CSR/CSC tensors reject .T; the adjoint must come from transpose(0, 1).
    torch = pytest.importorskip("torch")
    import spacecore as sc

    ctx = sc.Context(sc.TorchOps(), torch.float64)
    X = sc.DenseCoordinateSpace((2,), ctx)
    dense = ctx.asarray([[0.0, 2.0], [3.0, 0.0]])
    S = dense.to_sparse_csr() if layout == "csr" else dense.to_sparse_csc()
    op = sc.SparseLinOp(S, X, X, ctx)
    x = X.element(ctx.asarray([1.0, -2.0]))
    torch.testing.assert_close(op(x).value, dense @ x.value)
    torch.testing.assert_close(op.H(x).value, dense.T @ x.value)


@pytest.mark.parametrize("returned", ["slice", "detach"])
def test_compiled_while_loop_carry_may_share_storage(ops, returned):
    import torch

    def run(x):
        def step(state):
            count, value = state
            alias = value[:] if returned == "slice" else value.detach()
            return count + 1, alias

        return ops.while_loop(lambda state: state[0] < 2, step, (0, x))[1]

    x = torch.tensor([1.0, 2.0])
    torch.testing.assert_close(torch.compile(run, fullgraph=True)(x), x)


@pytest.mark.regression("torch-dense-batched-loop-alias")
def test_two_dense_vapply_calls_in_a_compiled_loop():
    # Row-major (2, 5) block: the _A2T view was lifted twice (aliasing); A2 @ v.T broke carry strides.
    torch = pytest.importorskip("torch")
    import spacecore as sc

    ctx = sc.Context(sc.TorchOps(), torch.float64)
    X = sc.DenseCoordinateSpace((5,), ctx)
    M = np.random.default_rng(0).normal(size=(5, 5))
    M = M + M.T
    A = sc.DenseLinOp(ctx.asarray(M), X, X, ctx)
    f = torch.compile(lambda x: ctx.ops.fori_loop(0, 3, lambda i, y: A.vapply(A.vapply(y)) / 10, x), fullgraph=True)
    x = X.stacked(2).element(torch.ones(2, 5, dtype=torch.float64))
    expected = x.value.numpy()
    for _ in range(3):
        expected = expected @ M @ M / 10
    result = f(x)
    assert result.space == x.space
    np.testing.assert_allclose(result.value.numpy(), expected, rtol=1e-12)


@pytest.mark.regression("torch-space-pickle-cached-namespace")
def test_space_pickle_after_using_torch_namespace(ops):
    import pickle
    import spacecore as sc

    ctx = sc.Context(ops, ops.torch.float64)
    space = sc.DenseCoordinateSpace((2,), ctx, check_level="strict")
    assert ops.xp is not None
    restored = pickle.loads(pickle.dumps(space))
    assert restored == space
    assert restored.check_level == "strict"
    x = restored.element(ctx.asarray([1, 2]))
    y = restored.element(ctx.asarray([2, 3]))
    ops.torch.testing.assert_close(restored.add(x, y).value, ctx.asarray([3, 5]))


@pytest.mark.regression("torch-scalar-extrema")
def test_torch_extrema_accept_python_scalars(ops):
    import torch

    # An SDPLab eigenvalue clip passes a Python zero, including inside compiled code.
    def clip(x):
        return ops.minimum(1.123456789, ops.maximum(x, 0.0))

    x = torch.tensor([-1.0, 0.25, 2.0], dtype=torch.float64, requires_grad=True)
    for run in (clip, torch.compile(clip, fullgraph=True)):
        y = run(x)
        torch.testing.assert_close(y, x.clamp(0.0, 1.123456789), atol=0, rtol=0)
        torch.testing.assert_close(torch.autograd.grad(y.sum(), x)[0], x.new_tensor([0, 1, 0]))
    out = torch.empty_like(x)
    assert ops.maximum(0.0, x.detach(), out=out) is out
    torch.testing.assert_close(out, x.clamp_min(0))
    torch.testing.assert_close(ops.minimum(x, 0.0), x.clamp_max(0))
