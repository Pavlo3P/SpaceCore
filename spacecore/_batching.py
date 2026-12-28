from __future__ import annotations

import warnings
from typing import Any

import optree

from .space.base import CoordinateSpace, RealField, VectorSpace
from .space.checks import _run_checks
from .space._capabilities import _CAP_COORDINATE, _CAP_INNER, require

# Shared batched-evaluation helpers used by both LinOp and Functional. They live
# here (rather than in functional/_base) so the linop and functional batched
# methods share one implementation and one warn-once registry.
_VMAP_FALLBACK_WARNED: set[tuple[type, str]] = set()
_VMAP_FALLBACK_WARN_BATCH = 32


def _broadcast_space_element(space: Any, value: Any, n: int) -> Any:
    """Broadcast a single space element to a leading-axis batch of size ``n``."""
    from .space import TreeSpace

    if isinstance(space, TreeSpace):
        return space._map(lambda part, leaf: _broadcast_space_element(part, leaf, n), value)
    if isinstance(space, CoordinateSpace):
        return space.ops.broadcast_to(value, (n, *space.shape))
    # Broadcast native leaves independently, without constructing flat coordinates.
    def broadcast(leaf: Any) -> Any:
        # A native zero can be a Python scalar with no array shape or backend dtype.
        if not hasattr(leaf, "shape"):
            leaf = space.ctx.asarray(leaf)
        return space.ops.broadcast_to(leaf, (n, *leaf.shape))

    return optree.tree_map(broadcast, value, namespace="spacecore")


def _batched_zeros(space: Any, leading: tuple[int, ...]) -> Any:
    """Return a batched zero element of ``space`` with leading shape ``leading``."""
    from .space import TreeSpace

    # Product spaces preserve their container and the leading axes on every leaf.
    if isinstance(space, TreeSpace):
        return space.unflatten_tree([_batched_zeros(part, leading) for part in space.leaf_spaces])
    if not hasattr(space, "shape"):
        return _broadcast_space_element(space, space._zeros_core(), leading[0])
    return space.ops.zeros(leading + tuple(space.shape), dtype=space.dtype)


def _check_batched(space: Any, xs: Any) -> None:
    """Raise if ``xs`` is not a leading-axis batch of elements of ``space``."""
    if isinstance(space, VectorSpace) and not isinstance(space, (CoordinateSpace, RealField)):
        # Without coordinates, "element or batch" means a member or an element of the stack.
        try:
            space._check_member(xs)
            return
        except Exception:
            pass
        space.stacked(_leading_batch_size(space, xs, require_axis=True))._check_member(xs)
        return
    # Scalar fields already validate real arrays with arbitrary leading axes.
    _run_checks(space, xs, allow_leading=True)


def _check_scalar_shape(values: Any, shape: tuple[int, ...]) -> None:
    """Raise if scalar output does not have ``shape``.

    ``shape`` is ``()`` for a single evaluation and the leading batch shape for a
    batched one; the message distinguishes the two, since this now guards every
    ``Functional.value``/``vvalue`` rather than only the batched paths.
    """
    value_shape = tuple(getattr(values, "shape", ()))
    if value_shape != shape:
        kind = "scalar output" if shape == () else "scalar batch output"
        raise ValueError(f"Expected {kind} with shape {shape}, got {value_shape}.")


def _leading_batch_size(
    space: Any, xs: Any, *, require_axis: bool = False, check_leaves: bool = False
) -> int:
    """Read the leading array axis; unshaped values give zero unless a batch is required."""
    from .space import TreeSpace

    if isinstance(space, TreeSpace):
        return _leading_batch_size(space.leaf_spaces[0], space._components(xs)[0], require_axis=require_axis)
    shape = getattr(xs, "shape", None)
    if shape is None:
        # Native leaves may have different element shapes but must share one batch axis.
        leaves = optree.tree_leaves(xs, namespace="spacecore")
        shape = getattr(leaves[0], "shape", ()) if leaves else ()
        if check_leaves and shape and any(
            not getattr(leaf, "shape", ()) or leaf.shape[0] != shape[0] for leaf in leaves[1:]
        ):
            raise ValueError("Native batch leaves must have the same leading axis length.")
    if shape:
        return shape[0]
    if require_axis:
        raise ValueError("A batch needs an array leaf with a leading axis.")
    return 0


def _leading_shape(space: Any, value: Any) -> tuple[int, ...]:
    """Read the batch axes of coordinates, a tree of coordinates, or a native element."""
    from .space import TreeSpace

    if isinstance(space, TreeSpace):
        return _leading_shape(space.leaf_spaces[0], space._components(value)[0])
    base = getattr(space, "shape", None)
    if base is None:
        # The native batch protocol exposes one leading axis without requiring coordinates.
        return (_leading_batch_size(space, value, require_axis=True),)
    shape = tuple(getattr(value, "shape", ()))
    return shape[:-len(base)] if base else shape


def _warn_vmap_fallback_once(obj: Any, method: str, batch_size: int) -> None:
    """Warn once per class/method for NumPy-style Python-loop batched fallback."""
    # Warn once per (class, method) when a large batch loops in Python.
    if batch_size <= _VMAP_FALLBACK_WARN_BATCH or obj.ops.has_native_vmap:
        return
    key = (type(obj), method)
    if key in _VMAP_FALLBACK_WARNED:
        return
    _VMAP_FALLBACK_WARNED.add(key)
    warnings.warn(
        f"{type(obj).__name__}.{method} falls back to a Python loop on this backend "
        "(no native vmap); this is O(batch). Provide a vectorized batched override, "
        "or use JAX/Torch.",
        RuntimeWarning,
        stacklevel=3,
    )


def _batched_real_inner(space: Any, xs: Any, ys: Any) -> Any:
    """Return ``space.real_inner(xs[i], ys[i])`` for a leading-axis batch."""
    return space.ops.real(_batched_inner(space, xs, ys))


def _batched_real_pairing(space: Any, c: Any, xs: Any) -> Any:
    """Return ``space.real_inner(c, xs[i])`` for one element ``c`` and a leading-axis batch."""
    # Re <c, x_i>_X = pair(R c, x_i).
    return space._vpair_core(c if space.is_euclidean else space._riesz_core(c), xs)


def _batched_inner(space: Any, xs: Any, ys: Any) -> Any:
    """Return ``space.inner(xs[i], ys[i])`` for a leading-axis batch."""
    require(space, _CAP_COORDINATE, "_batched_inner")
    require(space, _CAP_INNER, "_batched_inner")
    # Row-wise <x_i, y_i> = conj(x_i) . R y_i on flat coordinates.
    xs_flat = space._flatten_batch_core(xs)
    ys_dual = ys if space.is_euclidean else space._riesz_core(ys)
    ys_flat = space._flatten_batch_core(ys_dual)
    return space.ops.sum(space.ops.conj(xs_flat) * ys_flat, axis=1)
