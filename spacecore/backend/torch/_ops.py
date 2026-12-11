from __future__ import annotations


from typing import TYPE_CHECKING, Any, Callable, Literal, Sequence, Tuple, Type, cast

import numpy as np
import torch

from .._eager import EagerControlFlowMixin
from .._family import BackendFamily
from .._ops import BackendOps
from ...types import ArrayLike, DenseArray, DType, Index, SparseArray


if TYPE_CHECKING:
    from torch import Tensor
    NativeArray = Tensor
else:
    NativeArray = DenseArray


class _TorchTree:
    """``torch.utils._pytree`` with ``jax.tree_util``'s argument order."""

    @staticmethod
    def tree_flatten(x: Any) -> Any:
        from torch.utils import _pytree
        return _pytree.tree_flatten(x)

    @staticmethod
    def tree_unflatten(structure: Any, leaves: Any) -> Any:
        from torch.utils import _pytree
        return _pytree.tree_unflatten(list(leaves), structure)


class _UncoalescedValues(torch.autograd.Function):
    """A live COO values view with the sparse-matrix derivative at duplicate coordinates."""

    @staticmethod
    def forward(ctx, matrix):
        ctx.shape = matrix.shape
        ctx.save_for_backward(matrix._indices())
        return matrix._values()

    @staticmethod
    def backward(ctx, grad):
        # A matrix product gives equal derivatives to all occurrences of one coordinate.
        # Sparse gradients store that derivative once, including when the input has duplicates.
        (indices,) = ctx.saved_tensors
        coords, groups = indices.unique(dim=1, return_inverse=True)
        positions = torch.arange(grad.numel(), device=grad.device)
        sample = groups.new_empty(coords.shape[1]).scatter_(0, groups, positions)
        return torch.sparse_coo_tensor(coords, grad[sample], ctx.shape)


class _TorchSparseProduct:
    """Keep native eager multiplication and expose dense storage components to Dynamo."""

    def __init__(self, matrix, row, col, values, adjoint=False):
        self.matrix, self.row, self.col = matrix, row, col
        self.values, self.adjoint, self.rows = values, adjoint, matrix.shape[0]

    def __call__(self, rhs):
        if not torch.compiler.is_compiling():
            # Conjugating the input and output lets the cached transpose share live complex values.
            return (self.matrix @ rhs.conj()).conj_physical() if self.adjoint else self.matrix @ rhs
        weights = self.values.conj() if self.adjoint else self.values
        if rhs.ndim == 2:
            weights = weights[:, None]
        return rhs.new_zeros((self.rows, *rhs.shape[1:])).index_add(0, self.row, weights * rhs[self.col])


class TorchOps(EagerControlFlowMixin, BackendOps[NativeArray]):
    """
    Backend operations on PyTorch tensors (strided dense, or any sparse layout).

    Methods delegate to ``torch`` and ``torch.linalg``, so dtypes, devices and autograd
    follow PyTorch; ``sanitize_dtype(None)`` is ``torch.get_default_dtype()``.
    ``ops.torch`` is an explicit PyTorch-only escape hatch.
    """

    import torch as _torch

    # Concrete library handle exposed as ``Any`` so the portable protocols
    # (DenseArray/SparseArray) can be passed to typed PyTorch calls without a
    # cast at every boundary; mirrors the base ``xp: ClassVar[Any]`` design.
    torch: Any = _torch

    @property
    def xp(self) -> Any:
        """``array_api_compat.torch``, imported on use (it fails on a mocked torch, e.g. in docs).

        Not a ``cached_property``: on Python 3.11 that takes an RLock, which Dynamo cannot
        enter, and a cached module would not pickle. A repeated import is a dictionary lookup.
        """
        import array_api_compat.torch as xp

        return xp

    _family = BackendFamily.torch.value
    _allow_sparse = True

    _sparse_layouts = (
        torch.sparse_coo,
        torch.sparse_csr,
        torch.sparse_csc,
        torch.sparse_bsr,
        torch.sparse_bsc,
    )

    @classmethod
    def install_pytree_protocol(cls) -> None:
        """
        Register SpaceCore containers as torch pytree nodes.

        Torch takes children as a list and calls ``unflatten(children, context)``, the
        reverse of :class:`~spacecore.backend._container.PyTreeNode`'s order; this adapter
        translates. ``torch.utils._pytree`` is private API. Registering there also covers
        the C++ pytree, and a breaking change degrades to a registry warning.
        """
        import torch.utils._pytree as torch_pytree

        from .._container import registry

        # torch's pytree wants flatten -> (list, aux) and unflatten(children, aux).
        def registrar(klass: type) -> None:
            def flatten(obj: Any) -> tuple[list[Any], Any]:
                children, aux = obj.tree_flatten()
                return list(children), aux

            def unflatten(children: Any, aux: Any) -> Any:
                return klass.tree_unflatten(aux, tuple(children))

            torch_pytree.register_pytree_node(klass, flatten, unflatten)

        registry.register_backend("torch", registrar)

    @staticmethod
    def _defined_kwargs(**kwargs: Any) -> dict[str, Any]:
        return {key: value for key, value in kwargs.items() if value is not None}

    @property
    def dense_array(self) -> Type[Any]:
        """
        Dense array type using PyTorch.

        Returns
        -------
            Concrete dense tensor class accepted by this backend.

        See:
            https://docs.pytorch.org/docs/stable/tensors.html
        """
        return self.torch.Tensor

    @property
    def sparse_array(self) -> Tuple[Type[Any], ...]:
        """
        Sparse array type tuple using PyTorch.

        Returns
        -------
            Tensor class accepted by this backend for sparse tensor layouts.

        See:
            https://docs.pytorch.org/docs/stable/sparse.html
        """
        return (self.torch.Tensor,)

    def is_dense(self, x: Any) -> bool:
        """
        Check whether an object is a dense PyTorch tensor.

        Input:
            x: Object to inspect.

        Output:
            Boolean indicating whether x is a strided PyTorch tensor.

        See:
            https://docs.pytorch.org/docs/stable/tensor_attributes.html#torch-layout
        """
        return isinstance(x, self.torch.Tensor) and x.layout == self.torch.strided

    def is_sparse(self, x: Any) -> bool:
        """
        Check whether an object is a sparse PyTorch tensor.

        Input:
            x: Object to inspect.

        Output:
            Boolean indicating whether x is a PyTorch tensor with a sparse layout.

        See:
            https://docs.pytorch.org/docs/stable/sparse.html
        """
        return isinstance(x, self.torch.Tensor) and x.layout in self._sparse_layouts

    def sanitize_dtype(self, dtype: DType | None) -> DType:
        """Normalize a dtype for torch; ``None`` gives ``torch.get_default_dtype()`` and NumPy dtypes map to their torch equivalents."""
        # Torch dtypes and Python types map directly; the rest go through NumPy dtype names.
        if dtype is None:
            return self.torch.get_default_dtype()
        if isinstance(dtype, self.torch.dtype):
            return dtype
        if dtype is float:
            return self.torch.get_default_dtype()
        if dtype is complex:
            return (
                self.torch.complex128
                if self.torch.get_default_dtype() == self.torch.float64
                else self.torch.complex64
            )
        if dtype is int:
            return self.torch.int64
        if dtype is bool:
            return self.torch.bool

        try:
            np_dtype = np.dtype(dtype)
        except Exception as e:
            raise TypeError(f"Invalid dtype specifier for PyTorch: {dtype!r}.") from e

        # NumPy and torch share the names of the dtypes they both support.
        torch_dtype = getattr(self.torch, np_dtype.name, None)
        if isinstance(torch_dtype, self.torch.dtype):
            return torch_dtype
        raise TypeError(f"Dtype {np_dtype!r} is not supported by PyTorch.")

    def assparse(
        self,
        x: Any,
        *,
        format: Literal["coo", "csr", "csc"] = "coo",
        dtype: DType | None = None,
        device: Any | None = None,
    ) -> SparseArray:
        """Convert to a torch sparse tensor (COO, CSR or CSC); SciPy inputs go through COO indices and values."""
        self._reject_complex_to_real(x, dtype, operation="assparse")
        dtype = self.sanitize_dtype(dtype) if dtype is not None else None
        # Already a torch sparse tensor: move/cast, then convert the layout.
        if self.is_sparse(x):
            y = x.to(dtype=dtype, device=device) if dtype is not None or device is not None else x
            if format == "coo":
                return y.to_sparse_coo()
            if format == "csr":
                return y.to_sparse_csr()
            if format == "csc":
                return y.to_sparse_csc()
            raise ValueError(f"Unknown sparse format: {format!r}")

        # SciPy is optional; its sparse input converts via COO triplets, dense input directly.
        try:
            import scipy.sparse as sps
        except Exception:
            sps = None

        if sps is not None and sps.issparse(x):
            coo = cast(Any, x).tocoo()
            indices = self.torch.as_tensor(
                np.vstack((coo.row, coo.col)),
                dtype=self.torch.int64,
                device=device,
            )
            values = self.torch.as_tensor(coo.data, dtype=dtype, device=device)
            out = self.torch.sparse_coo_tensor(indices, values, coo.shape, device=device)
        else:
            out = cast(Any, self.asarray(x, dtype=dtype, device=device)).to_sparse_coo()

        # Built as COO; convert to the requested layout.
        if format == "coo":
            return out.coalesce()
        if format == "csr":
            return out.to_sparse_csr()
        if format == "csc":
            return out.to_sparse_csc()
        raise ValueError(f"Unknown sparse format: {format!r}")

    def asarray(
        self,
        x: Any,
        dtype: DType | None = None,
        *,
        device: Any | None = None,
        copy: bool | None = None,
        backend_kwargs: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> NativeArray:
        self._reject_complex_to_real(x, dtype, operation="asarray")
        # Merge backend kwargs; densify sparse input; copy only on request.
        kwargs = {} if backend_kwargs is None else dict(backend_kwargs)
        kwargs.update(extra_kwargs)
        if device is not None:
            kwargs["device"] = device
        dtype = self.sanitize_dtype(dtype) if dtype is not None else None
        if self.is_sparse(x):
            x = x.to_dense()
        out = self.torch.as_tensor(x, dtype=dtype, **kwargs)
        return out.clone() if copy else out

    def astype(
        self,
        x: DenseArray,
        dtype: DType | None,
        *,
        copy: bool = True,
        non_blocking: bool = False,
        memory_format: Any | None = None,
        backend_kwargs: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> NativeArray:
        if dtype is None:
            return cast(NativeArray, x)
        self._reject_complex_to_real(x, dtype, operation="astype")
        kwargs = {} if backend_kwargs is None else dict(backend_kwargs)
        kwargs.update(extra_kwargs)
        kwargs.update(self._defined_kwargs(memory_format=memory_format))
        return cast(Any, x).to(
            dtype=self.sanitize_dtype(dtype),
            non_blocking=non_blocking,
            copy=copy,
            **kwargs,
        )

    def empty(
        self,
        shape: Tuple[int, ...],
        dtype: DType | None = None,
        *,
        out: DenseArray | None = None,
        layout: Any | None = None,
        device: Any | None = None,
        requires_grad: bool = False,
        pin_memory: bool = False,
        memory_format: Any | None = None,
    ) -> NativeArray:
        return self.torch.empty(
            shape,
            out=out,
            dtype=self.sanitize_dtype(dtype) if dtype is not None else None,
            requires_grad=requires_grad,
            pin_memory=pin_memory,
            **self._defined_kwargs(layout=layout, device=device, memory_format=memory_format),
        )

    def zeros(
        self,
        shape: Tuple[int, ...],
        dtype: DType | None = None,
        *,
        out: DenseArray | None = None,
        layout: Any | None = None,
        device: Any | None = None,
        requires_grad: bool = False,
    ) -> NativeArray:
        return self.torch.zeros(
            shape,
            out=out,
            dtype=self.sanitize_dtype(dtype) if dtype is not None else None,
            requires_grad=requires_grad,
            **self._defined_kwargs(layout=layout, device=device),
        )

    def zeros_like(
        self,
        x: DenseArray,
        dtype: DType | None = None,
        *,
        layout: Any | None = None,
        device: Any | None = None,
        requires_grad: bool = False,
        memory_format: Any | None = None,
    ) -> NativeArray:
        return self.torch.zeros_like(
            x,
            dtype=self.sanitize_dtype(dtype) if dtype is not None else None,
            requires_grad=requires_grad,
            **self._defined_kwargs(layout=layout, device=device, memory_format=memory_format),
        )

    def arange(
        self,
        start: int,
        stop: int | None = None,
        step: int | None = None,
        dtype: DType | None = None,
        *,
        out: DenseArray | None = None,
        layout: Any | None = None,
        device: Any | None = None,
        requires_grad: bool = False,
    ) -> NativeArray:
        # NumPy's arange overloads, forwarding torch-only options.
        kwargs = self._defined_kwargs(out=out, layout=layout, device=device)
        kwargs["requires_grad"] = requires_grad
        dtype = self.sanitize_dtype(dtype) if dtype is not None else None
        if stop is None:
            return self.torch.arange(start, dtype=dtype, **kwargs)
        if step is None:
            return self.torch.arange(start, stop, dtype=dtype, **kwargs)
        return self.torch.arange(start, stop, step, dtype=dtype, **kwargs)

    def sum(
        self,
        x: DenseArray,
        axis: int | Sequence[int] | None = None,
        keepdims: bool = False,
        dtype: DType | None = None,
        *,
        out: DenseArray | None = None,
    ) -> NativeArray:
        # NumPy keyword names mapped to torch's dim/keepdim.
        kwargs = {"dim": self._to_axis_tuple(axis), "keepdim": keepdims}
        if dtype is not None:
            kwargs["dtype"] = self.sanitize_dtype(dtype)
        if out is not None:
            kwargs["out"] = out
        return self.torch.sum(x, **kwargs)

    def matmul(
        self,
        a: DenseArray,
        b: DenseArray,
        backend_kwargs: dict[str, Any] | None = None,
        *,
        out: DenseArray | None = None,
    ) -> NativeArray:
        kwargs = {} if backend_kwargs is None else dict(backend_kwargs)
        if out is not None:
            kwargs["out"] = out
        return self.torch.matmul(a, b, **kwargs)

    def is_tracing(self) -> bool:
        """Whether ``torch.compile`` is tracing; Dynamo folds this to a constant in the graph."""
        return self.torch.compiler.is_compiling()

    def _matvec(self, M: DenseArray, v: DenseArray) -> NativeArray:
        # torch.compile (Inductor) lowers matrix @ 1-D vector to a generated OpenMP reduction
        # instead of BLAS: on CPU about 4x slower than eager. A one-column matrix stays on mm.
        return (M @ v[:, None])[:, 0] if self.is_tracing() else M @ v

    def _sparse_actions(self, matrix: Any, adjoint: Any) -> tuple[Callable, Callable]:
        torch = self.torch
        coo = matrix.to_sparse_coo()
        row, col = coo._indices()
        if matrix.layout == torch.sparse_coo:
            if coo.is_coalesced():
                values = coo.values()
            elif coo.requires_grad:
                values = _UncoalescedValues.apply(coo)
            else:
                values = coo._values()
        else:
            values = matrix.values().reshape(-1)
        # Drop the sparse view base for Dynamo while retaining values' storage and autograd edge.
        values = torch.ops.aten._unsafe_view(values, values.shape)
        # Block sparse matrix multiplication depends on the device and BLAS build.
        forward = coo if matrix.layout in (torch.sparse_bsr, torch.sparse_bsc) else matrix
        # Torch's COO transpose can copy values. This transpose shares them across in-place updates.
        transpose = torch.sparse_coo_tensor(torch.stack((col, row)), values, matrix.shape[::-1])
        # Solvers lift both coordinates into while_loop. Reuse the transpose storage to avoid aliased inputs.
        row = transpose._indices()[1]
        return (_TorchSparseProduct(forward, row, col, values),
                _TorchSparseProduct(transpose, col, row, values, adjoint=True))

    def _sparse_transpose(self, A: SparseArray) -> Any:
        return A.transpose(0, 1)  # CSR/CSC reject .T; transpose(0, 1) keeps the layout

    def _straight_through(self, value: Any, surrogate: Callable[[], Any]) -> Any:
        proxy = surrogate()
        return value.detach() + (proxy - proxy.detach())  # adds exactly zero to the value

    def _tree_leaves(self, layout, value, nested):
        if not self.is_tracing():
            return super()._tree_leaves(layout, value, nested)
        from collections import defaultdict
        import optree
        from optree.utils import total_order_sorted

        def parts(node):
            if type(node) is dict or type(node) is defaultdict:
                # Flattened here in optree's key order: Dynamo records insertion order in optree's
                # dict metadata, and Torch 2.15 cannot wrap that metadata object at all.
                keys = tuple(total_order_sorted(node))
                return [node[k] for k in keys], (getattr(node, "default_factory", None), keys)
            children, metadata, _, _ = optree.tree_flatten_one_level(node, **layout.options)
            return children, metadata

        leaves = []

        def matches(template, node):
            if optree.tree_is_leaf(template, **layout.options):
                leaves.append(node)
                return nested or optree.tree_is_leaf(node, **layout.options)
            if type(template) is not type(node):
                return False
            expected, meta = parts(template)
            actual, other = parts(node)
            return ((meta is other or meta == other) and len(expected) == len(actual)
                    and all(matches(a, b) for a, b in zip(expected, actual)))

        return tuple(leaves) if matches(layout.template, value) else None

    def _tree_unflatten(self, layout, leaves):
        if not self.is_tracing():
            return super()._tree_unflatten(layout, leaves)
        import optree
        # A captured optree spec cannot rebuild dictionaries in Dynamo; use the stored leaf indices.
        return optree.tree_map(lambda i: leaves[i], layout.template, **layout.options)

    def _krylov_tree(self) -> Any:
        # Compiled torch indexes the basis with a traced counter, so leaves are stacked as on JAX;
        # eager torch keeps a list, which never copies the basis.
        return _TorchTree if self.is_tracing() else None

    def _as_carry(self, leaves: Any) -> tuple[Any, ...]:
        # A view or detached tensor can alias another leaf without being the same Python object.
        # Torch control flow requires independent tensor storage at every boundary.
        return tuple(x.clone() if self.torch.is_tensor(x) else self.torch.as_tensor(x) for x in leaves)

    def while_loop(self, cond_fun: Callable[[Any], Any], body_fun: Callable[[Any], Any], init_val: Any) -> Any:
        """Eagerly a Python loop; under ``torch.compile`` torch's native ``while_loop``, one graph."""
        if not self.torch.compiler.is_compiling():
            return super().while_loop(cond_fun, body_fun, init_val)
        from torch.utils import _pytree

        leaves, spec = _pytree.tree_flatten(init_val)

        def body(*xs: Any) -> tuple[Any, ...]:
            out = body_fun(_pytree.tree_unflatten(list(xs), spec))
            return self._as_carry(_pytree.tree_flatten(out)[0])

        def cond(*xs: Any) -> Any:
            # A predicate may return a carried flag unchanged; torch rejects that as aliasing.
            return self._as_carry((cond_fun(_pytree.tree_unflatten(list(xs), spec)),))[0]

        # The body may also close over an initial tensor (for example, a solver initialized at its data).
        out = self.torch.while_loop(cond, body, self._as_carry(leaves))
        return _pytree.tree_unflatten(list(out), spec)

    def take(self, x: DenseArray, indices: DenseArray, axis: int | None = None) -> NativeArray:
        """NumPy's ``take``: a 0-d index drops ``axis``. ``index_select`` also compiles with a traced index."""
        t = self.torch
        indices = t.as_tensor(indices, device=x.device)
        if axis is None:
            return t.take(x, indices.long())  # torch.take needs int64 indices; NumPy takes any int dtype
        out = t.index_select(x, axis, indices.reshape(-1))
        return out.squeeze(axis) if indices.ndim == 0 else out.reshape(
            (*x.shape[:axis], *indices.shape, *x.shape[axis + 1:]))

    def index_set(self, x: DenseArray, index: Index, values: Any, *, copy: bool = True) -> NativeArray:
        """Under ``torch.compile`` a traced scalar row index is written with ``index_copy``."""
        t = self.torch
        row = index[0] if isinstance(index, tuple) and len(index) == 1 else index
        if copy and t.is_tensor(row) and row.ndim == 0 and t.compiler.is_compiling():
            values = t.as_tensor(values, dtype=x.dtype, device=x.device)
            return x.index_copy(0, row.reshape(1), values.expand(x.shape[1:]).unsqueeze(0))
        return super().index_set(x, index, values, copy=copy)

    def fori_loop(self, lower: Any, upper: Any, body_fun: Callable[[Any, Any], Any], init_val: Any) -> Any:
        """Eagerly a Python ``for``; under ``torch.compile`` a native ``while_loop`` (traced bounds)."""
        if not self.torch.compiler.is_compiling():
            return super().fori_loop(lower, upper, body_fun, init_val)
        _, out = self.while_loop(lambda s: s[0] < upper, lambda s: (s[0] + 1, body_fun(s[0], s[1])),
                                 (lower, init_val))
        return out

    def cond(self, pred: Any, true_fun: Callable[..., Any], false_fun: Callable[..., Any], *operands: Any) -> Any:
        """Eagerly a Python branch; under ``torch.compile`` torch's native ``cond``."""
        if not self.torch.compiler.is_compiling():
            return super().cond(pred, true_fun, false_fun, *operands)
        from torch.utils import _pytree

        # torch.cond takes and returns flat tensor tuples only, so registered elements cross it
        # as leaves. The output structure comes from tracing true_fun once outside the cond
        # (branches are pure and share a structure, as in jax.lax.cond); that unused trace is
        # dead code Inductor removes, so it costs trace time only.
        in_leaves, in_spec = _pytree.tree_flatten(operands)
        out_spec = _pytree.tree_structure(true_fun(*operands))

        def branch(fun: Callable[..., Any]) -> Callable[..., Any]:
            def run(*xs: Any) -> tuple[Any, ...]:
                leaves = _pytree.tree_leaves(fun(*_pytree.tree_unflatten(list(xs), in_spec)))
                return self._as_carry(leaves)
            return run

        out = self.torch.cond(self.torch.as_tensor(pred), branch(true_fun), branch(false_fun), tuple(in_leaves))
        return _pytree.tree_unflatten(list(out), out_spec)

    def sparse_matmul(
        self,
        a: SparseArray,
        b: DenseArray,
        *,
        reduce: Literal["sum", "mean", "amax", "amin"] = "sum",
    ) -> NativeArray:
        """
        Matrix-multiply a sparse tensor by a dense tensor using PyTorch.

        Input:
            a: Sparse backend tensor; b: Dense backend tensor or vector.

        Output:
            Dense backend tensor.

        See:
            https://docs.pytorch.org/docs/stable/generated/torch.sparse.mm.html
        """
        # torch.sparse.mm wants a matrix: lift a vector to one column, then drop it.
        kwargs = {"reduce": reduce} if reduce != "sum" else {}
        if b.ndim == 1:
            return self.torch.sparse.mm(a, b[:, None], **kwargs)[:, 0]
        return self.torch.sparse.mm(a, b, **kwargs)

    def vmap(
        self,
        fn: Callable,
        in_axes: int | Sequence[int | None] | None = 0,
        out_axes: int | Sequence[int | None] | None = 0,
    ) -> Callable:
        """Vectorize a function using ``torch.vmap``."""
        return self.torch.vmap(fn, in_dims=in_axes, out_dims=out_axes)

    @property
    def has_native_vmap(self) -> bool:
        """Return ``True`` because supported PyTorch versions provide native ``vmap``."""
        return True

    def eigh(
        self,
        x: DenseArray,
        backend_kwargs: dict[str, Any] | None = None,
        UPLO: Literal["L", "U"] = "L",
        *,
        out: tuple[DenseArray, DenseArray] | None = None,
    ) -> tuple[NativeArray, NativeArray]:
        if self.is_sparse(x):
            raise TypeError("eigh requires a dense array; sparse input is not supported.")
        kwargs = {} if backend_kwargs is None else dict(backend_kwargs)
        kwargs.update(self._defined_kwargs(out=out))
        eigenvalues, eigenvectors = self.torch.linalg.eigh(x, UPLO=UPLO, **kwargs)
        # Same ordering/gauge normalization as the neutral method: Torch's raw
        # complex Hermitian eigenvectors come back as -1 times NumPy's and JAX's.
        return self._order_eigenpairs(eigenvalues, eigenvectors)

    def norm(
        self,
        x: DenseArray,
        ord: int | str | None = None,
        axis: int | Sequence[int] | None = None,
        keepdims: bool = False,
        *,
        dtype: DType | None = None,
        out: DenseArray | None = None,
    ) -> NativeArray:
        return self.torch.linalg.norm(
            x,
            ord=ord,
            dim=axis,
            keepdim=keepdims,
            dtype=self.sanitize_dtype(dtype) if dtype is not None else None,
            out=out,
        )

    def diagonal(self, x: DenseArray) -> NativeArray:
        # torch.diagonal spells the axes dim1/dim2; same trailing-two-axes
        # convention as the neutral method.
        return self.torch.diagonal(x, dim1=-2, dim2=-1)

    def _take_along_axis(self, x: DenseArray, indices: DenseArray, axis: int) -> NativeArray:
        return self.torch.take_along_dim(x, indices, dim=axis)

    def solve(
        self,
        A: DenseArray,
        b: DenseArray,
        backend_kwargs: dict[str, Any] | None = None,
        *,
        left: bool = True,
        out: DenseArray | None = None,
    ) -> NativeArray:
        kwargs = {} if backend_kwargs is None else dict(backend_kwargs)
        kwargs.update(self._defined_kwargs(out=out))
        return self.torch.linalg.solve(A, b, left=left, **kwargs)

    def svd(
        self,
        A: DenseArray,
        full_matrices: bool = True,
        backend_kwargs: dict[str, Any] | None = None,
        *,
        driver: str | None = None,
        out: DenseArray | tuple[DenseArray, DenseArray, DenseArray] | None = None,
    ) -> tuple[NativeArray, NativeArray, NativeArray]:
        kwargs = {} if backend_kwargs is None else dict(backend_kwargs)
        kwargs.update(self._defined_kwargs(driver=driver, out=out))
        U, s, Vh = self.torch.linalg.svd(A, full_matrices=full_matrices, **kwargs)
        return self._order_svd(U, s, Vh)

    def cholesky(
        self,
        A: DenseArray,
        backend_kwargs: dict[str, Any] | None = None,
        *,
        upper: bool = False,
        out: DenseArray | None = None,
    ) -> NativeArray:
        kwargs = {} if backend_kwargs is None else dict(backend_kwargs)
        kwargs.update(self._defined_kwargs(out=out))
        return self.torch.linalg.cholesky(A, upper=upper, **kwargs)

    def logsumexp(
        self,
        a: DenseArray,
        axis: int | Sequence[int] | None = None,
        b: DenseArray | None = None,
        keepdims: bool = False,
        return_sign: bool = False,
        *,
        out: DenseArray | None = None,
    ) -> NativeArray | tuple[NativeArray, NativeArray]:
        """Compute log-sum-exp, with SciPy's ``b`` and ``return_sign`` options, which torch lacks, implemented here."""
        dim = tuple(range(a.ndim)) if axis is None else axis
        # Fast path: plain torch.logsumexp.
        if b is None and not return_sign:
            return self.torch.logsumexp(a, dim=dim, keepdim=keepdims, out=out)
        # Weighted form: log|sum b exp(a - m)| + m with m = max a; the sign is kept apart.
        weights = self.ones_like(a) if b is None else b
        m = self.torch.amax(a, dim=dim, keepdim=True)
        total = self.sum(weights * self.torch.exp(a - m), axis=dim, keepdims=True)
        sign = self.torch.sign(total)
        result = self.torch.log(self.torch.abs(total)) + m
        if not keepdims:
            result = self.squeeze(result, axis)
            sign = self.squeeze(sign, axis)
        if return_sign:
            return result, sign
        if out is not None:
            cast(Any, out).copy_(result)
            return cast(NativeArray, out)
        return result

    def where(
        self,
        condition: DenseArray | bool,
        x: ArrayLike | float | complex,
        y: ArrayLike | float | complex,
        *,
        out: DenseArray | None = None,
    ) -> NativeArray:
        if out is None:
            return self.torch.where(condition, x, y)
        return self.torch.where(condition, x, y, out=out)

    def concatenate(
        self,
        arrays: Sequence[DenseArray],
        axis: int = 0,
        dtype: DType | None = None,
        *,
        out: DenseArray | None = None,
    ) -> NativeArray:
        if out is None:
            result = self.torch.cat(tuple(arrays), dim=axis)
        else:
            result = self.torch.cat(tuple(arrays), dim=axis, out=out)
        return self.astype(result, dtype) if dtype is not None else result

    def _copy(self, x: DenseArray) -> NativeArray:
        """Return a PyTorch clone of ``x`` (mutation primitive for index ops)."""
        return cast(Any, x).clone()

    def _scatter_add_inplace(
        self, y: DenseArray, index: Index, values: ArrayLike | float | complex
    ) -> None:
        """Add ``values`` into ``y`` at ``index`` in place; repeated indices accumulate, as in NumPy's ``add.at``."""
        t = self.torch
        parts = index if isinstance(index, tuple) else (index,)
        if any(isinstance(i, slice) or i is None or i is Ellipsis for i in parts):
            # Basic indexing selects each position once, so plain assignment cannot drop terms.
            y[index] = y[index] + values
            return
        # y[i] += v keeps only one term per repeated index; index_put_ accumulates them.
        idx = tuple(t.as_tensor(i, device=y.device).long() for i in parts)
        y.index_put_(idx, t.as_tensor(values, dtype=y.dtype, device=y.device).expand(y[idx].shape), accumulate=True)

    def ix_(self, *args: Any) -> Any:
        """
        Construct open mesh indices using PyTorch.

        Input:
            args: One-dimensional index arrays or array-like objects.

        Output:
            Tuple of broadcastable index tensors.

        See:
            https://docs.pytorch.org/docs/stable/generated/torch.meshgrid.html
        """
        # ix_ is meshgrid with 'ij' indexing on 1-D tensors.
        tensors = tuple(
            arg if isinstance(arg, self.torch.Tensor) else self.asarray(arg) for arg in args
        )
        return self.torch.meshgrid(*tensors, indexing="ij")

    def allclose_sparse(
        self, a: SparseArray, b: SparseArray, rtol: float = 1e-5, atol: float = 1e-8
    ) -> bool:
        """Compare two torch sparse tensors within tolerances, by densifying both."""
        self._require_two_sparse(a, b, noun="sparse tensors")
        return self.allclose(cast(Any, a).to_dense(), cast(Any, b).to_dense(), rtol=rtol, atol=atol)
