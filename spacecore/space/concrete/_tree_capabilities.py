"""Capability mixins and the dispatch subclasses TreeSpace picks from."""

from __future__ import annotations

import operator
from dataclasses import dataclass
from functools import reduce
from typing import TYPE_CHECKING, Any, Callable, Sequence, cast

import optree
from array_api_compat import array_namespace, is_array_api_obj
from numpy import isscalar

from ...backend import BackendOps, PyTreeNode
from ...backend._container import _TreeLayout
from ..base import (
    CoordinateSpace,
    InnerProductSpace,
    JordanAlgebraSpace,
)

from .._capabilities import (
    _CAP_INNER, _CAP_STAR, _CAP_JORDAN,
)

from ._dispatch import build_dispatch_classes
from ._tree_space import _TREE_REGISTRY, TreeSpace


class _LeafwiseHostMixin:
    """Type-only declarations of the TreeSpace host surface used by leaf mixins."""

    if TYPE_CHECKING:
        # Provided by the TreeSpace host these mixins are combined with; leaves
        # are narrowed to the relevant capability per method (see ``cast`` calls).
        @property
        def leaf_spaces(self) -> tuple[CoordinateSpace, ...]: ...
        @property
        def ops(self) -> BackendOps: ...
        @property
        def arity(self) -> int: ...
        def _components(self, x: Any) -> tuple[Any, ...]: ...
        def _from_components(self, parts: tuple[Any, ...], like: Any = None) -> Any: ...
        def _map(self, fn: Any, *xs: Any) -> Any: ...
        def _leafwise(self, fn: Callable[..., Any], *xs: Any) -> tuple[Any, ...]: ...


class _LeafwiseInnerProductMixin(_LeafwiseHostMixin):
    """Inner-product operations for trees whose leaves all support them."""

    def _inner_core(self, x: Any, y: Any) -> Any:
        """Return the sum of leaf inner products."""
        # Sum of the leaves' inner products.
        return reduce(operator.add, self._leafwise(lambda s, xi, yi: s._inner_core(xi, yi), x, y))

    def _riesz_core(self, x: Any) -> Any:
        """Apply each leaf space's Riesz map."""
        return self._map(lambda s, leaf: s._riesz_core(leaf), x)

    def _riesz_inverse_core(self, x: Any) -> Any:
        """Apply each leaf space's inverse Riesz map."""
        return self._map(lambda s, leaf: s._riesz_inverse_core(leaf), x)

    @property
    def is_euclidean(self) -> bool:
        """Return whether every leaf geometry is Euclidean."""
        leaf_spaces = cast("Sequence[InnerProductSpace]", self.leaf_spaces)
        return all(space.is_euclidean for space in leaf_spaces)


class _LeafwiseStarMixin(_LeafwiseHostMixin):
    """Star operation for trees whose leaves all support it."""

    def _star_core(self, x: Any) -> Any:
        """Return the leafwise star operation in the same tree structure."""
        return self._map(lambda s, leaf: s._star_core(leaf), x)


@dataclass(frozen=True)
class TreeSpectralDecomposition(PyTreeNode):
    """
    Leafwise Jordan spectral data, in leaf order.

    Parameters
    ----------
    eigvals : tuple
        Eigenvalues of each leaf.
    frames : tuple
        Spectral frames of each leaf.
    treedef : optree.PyTreeSpec or None, optional
        The producing space's structure, used by :meth:`to_tree`; ``None`` for hand-built
        data. It is static pytree data, so decompositions merged in one ``lax.cond`` or
        ``while_loop`` must agree on it.

    Notes
    -----
    Decompositions produced by a space carry its prepared layout. For hand-built decompositions
    compared under full-graph Torch, reuse the same ``treedef`` object.
    """

    eigvals: tuple[Any, ...]
    frames: tuple[Any, ...]
    treedef: Any = None

    def __post_init__(self):
        # Preserve the public optree field while retaining the producing space's compiled operations.
        layout = self.treedef
        if isinstance(layout, _TreeLayout):
            object.__setattr__(self, "_layout", layout)
            object.__setattr__(self, "treedef", layout.spec)

    @property
    def _structure(self):
        # Hand-built spectra and older pickles contain only the public optree spec.
        return getattr(self, "_layout", self.treedef)

    def __eq__(self, other: Any) -> Any:
        """Compare layouts and entries exactly, retaining backend Boolean scalars under tracing."""
        if type(self) is not type(other):
            return NotImplemented
        if self.treedef is not other.treedef and self._structure != other._structure:
            return False

        def equal_leaf(x, y):
            if x is y:
                return True
            # tree_map permits a subtree opposite a leaf; equality cannot broadcast trees or arrays.
            if not optree.tree_is_leaf(y, none_is_leaf=True) or getattr(x, "shape", ()) != getattr(y, "shape", ()):
                return False
            if type(x) is not type(y) and is_array_api_obj(x) and is_array_api_obj(y):
                array_namespace(x, y)  # mixed backends raise before comparing or transferring data
            same = x == y
            return same.all() if hasattr(same, "all") else same

        try:
            equal = optree.tree_map(equal_leaf, (self.eigvals, self.frames), (other.eigvals, other.frames),
                                    none_is_leaf=True)
        except (TypeError, ValueError):  # incompatible array namespaces or tree structures
            return False
        return reduce(operator.and_, optree.tree_leaves(equal), True)

    def __ne__(self, other: Any) -> Any:
        equal = self.__eq__(other)
        return NotImplemented if equal is NotImplemented else equal ^ True  # works on traced Booleans

    def __hash__(self) -> int:
        # Hash scalars normally; an array's identity hash would disagree with value equality.
        data = (self.eigvals, self.frames, self.treedef)
        if any(hasattr(x, "shape") and not isscalar(x) for x in optree.tree_leaves(data[:2])):
            raise TypeError("unhashable array-valued TreeSpectralDecomposition")
        return hash(data)

    def __repr__(self) -> str:
        """Summarize spectral arrays rather than dumping their full contents."""
        from ..._repr import summarize_value

        return (
            f"TreeSpectralDecomposition(eigvals={summarize_value(self.eigvals)}, "
            f"frames={summarize_value(self.frames)})"
        )

    def to_tree(self) -> Any:
        """Return the eigenvalues as a pytree matching the space ``treedef``.

        The result mirrors the tree structure (nested for a nested tree), each leaf
        holding that leaf's eigenvalue vector. It is a structure-only view: the
        leaves are eigenvalue-shaped, so it is **not** a member of the space and
        must not be fed back into space operations. Requires ``treedef`` (set on
        decompositions produced by :meth:`TreeSpace.spectral_decompose`).
        """
        # Rebuild the eigenvalues in the producing tree's structure.
        if self.treedef is None:
            raise ValueError(
                "TreeSpectralDecomposition.to_tree() requires 'treedef'; it is set "
                "only on decompositions produced by TreeSpace.spectral_decompose."
            )
        return self._structure.unflatten(self.eigvals)

    def tree_flatten(self):
        """Flatten spectral data for JAX pytree registration (``treedef`` is static aux)."""
        return (self.eigvals, self.frames), self._structure

    @classmethod
    def tree_unflatten(cls, aux: Any, children: Sequence[Any]) -> "TreeSpectralDecomposition":
        """Rebuild spectral data from JAX pytree children."""
        eigvals, frames = children
        return cls(tuple(eigvals), tuple(frames), treedef=aux)


class _LeafwiseJordanMixin(_LeafwiseHostMixin):
    """Jordan operations for trees whose leaves all support them."""

    def _jordan_core(self, x: Any, y: Any) -> Any:
        """Return the leafwise Jordan product."""
        return self._map(lambda s, xi, yi: s._jordan_core(xi, yi), x, y)

    def _spectrum_core(self, x: Any, *, structured: bool = False) -> Any:
        """Return the leaf Jordan spectra.

        By default (``structured=False``) the leaf spectra are concatenated in
        deterministic leaf order into one flat array — the direct-sum spectrum, as
        spectral norms and ``trace``/``determinant`` consume it. With
        ``structured=True`` the result mirrors the space ``treedef`` instead: a
        (possibly nested) pytree whose leaves hold each leaf's eigenvalue vector.
        The structured result is a structure-only view — its leaves are
        eigenvalue-shaped, so it is **not** a member of the space.
        """
        def spectrum(space, leaf):
            if structured and isinstance(space, TreeSpace):
                return space._spectrum_core(leaf, structured=True)
            return space._spectrum_core(leaf)

        parts = self._leafwise(spectrum, x)
        if structured:
            return self._from_components(parts)
        # Stacked leaves carry extra axes. Only the direct-sum view flattens them.
        flat = tuple(self.ops.ravel(part) if part.ndim != 1 else part for part in parts)
        return flat[0] if len(flat) == 1 else self.ops.concatenate(flat, axis=-1)

    def _spectral_decompose_core(self, x: Any) -> TreeSpectralDecomposition:
        """Return leafwise spectral data tagged with the space ``treedef``.

        Each tuple has one entry per immediate leaf. A child tree contributes
        its structured eigenvalues and frame tuple so :meth:`from_spectrum`
        can reconstruct it after a spectral transformation.
        """
        def decompose(space, leaf):
            data = space._spectral_decompose_core(leaf)
            # A child tree contributes its structured spectrum and its own frame tuple.
            return (data.to_tree(), data.frames) if isinstance(space, TreeSpace) else data

        decompositions = self._leafwise(decompose, x)
        return TreeSpectralDecomposition(
            eigvals=tuple(eigvals for eigvals, _frame in decompositions),
            frames=tuple(frame for _eigvals, frame in decompositions),
            treedef=self._layout,
        )

    def _from_spectrum_core(
        self,
        eigvals: TreeSpectralDecomposition,
        frame: Any = None,
    ) -> Any:
        """Reconstruct a tree element from leafwise spectral data."""
        # Accept only a TreeSpectralDecomposition of matching arity, then rebuild leafwise.
        decomposition = eigvals
        if frame is not None:
            raise TypeError("TreeSpace.from_spectrum expects TreeSpectralDecomposition only.")
        if not isinstance(decomposition, TreeSpectralDecomposition):
            raise TypeError(
                "TreeSpace.from_spectrum expects TreeSpectralDecomposition; "
                f"got {type(decomposition).__name__}."
            )
        if len(decomposition.eigvals) != self.arity or len(decomposition.frames) != self.arity:
            raise ValueError("TreeSpace.from_spectrum decomposition arity mismatch.")

        def rebuild(space, values, frames):
            if isinstance(space, TreeSpace):
                # Use the caller's transformed eigenvalues with the original child frames.
                child = TreeSpectralDecomposition(space.flatten_tree(values), frames)
                return space._from_spectrum_core(child)
            return space._from_spectrum_core(values, frames)

        return self._from_components(tuple(map(
            rebuild, self.leaf_spaces, decomposition.eigvals, decomposition.frames
        )))

    def _spectral_apply_core(self, x: Any, f: Callable[[Any], Any]) -> Any:
        """Apply each leaf space's spectral calculus independently."""
        return self._map(lambda s, leaf: s._spectral_apply_core(leaf, f), x)

    def _trace_core(self, x: Any) -> Any:
        """Return the direct-sum trace: the sum of the leaf traces."""
        # The trace of a direct product is the sum of the leaves' traces.
        return reduce(operator.add, self._leafwise(lambda s, leaf: s._trace_core(leaf), x))

    def _determinant_core(self, x: Any) -> Any:
        """Return the direct-sum determinant: the product of the leaf determinants."""
        # The determinant of a direct product is the product of the leaves' determinants.
        return reduce(operator.mul, self._leafwise(lambda s, leaf: s._determinant_core(leaf), x))

    def unit(self) -> Any:
        """Return the leafwise Jordan identity assembled into a tree element."""
        leaf_spaces = cast("Sequence[JordanAlgebraSpace]", self.leaf_spaces)
        return self._from_components(tuple(space.unit() for space in leaf_spaces))


_TREE_REGISTRY.update(build_dispatch_classes(
    TreeSpace,
    {_CAP_INNER: _LeafwiseInnerProductMixin, _CAP_STAR: _LeafwiseStarMixin, _CAP_JORDAN: _LeafwiseJordanMixin},
    prefix="_Tree",
    module_globals=globals(),
))
# The capability subclasses register as pytrees through ``PyTreeNode.__init_subclass__``.
TreeInnerProductSpace = _TreeInnerProductSpace  # noqa: F821 - bound by build_dispatch_classes; historical public name
