from __future__ import annotations

from typing import Any, Callable

import optree

# The structure of a single space: one leaf. Shared, so building a space makes no optree call.
_LEAF = optree.tree_structure(0, namespace="spacecore")


class SpaceTree:
    """
    The pytree structure of a space: its leaf spaces and how they nest.

    Every space owns one. An atomic space is a tree with one leaf, itself; a product
    space gives the pytree of its factors. Only structure lives here: what is done at
    each leaf is decided by the space that owns the tree.

    Parameters
    ----------
    structure : Space or pytree of Space
        A space, or any tuple, list, dict, named tuple or registered pytree of spaces.
    spec : optree.PyTreeSpec, optional
        A structure already known; ``structure`` is then its leaf spaces, in order.

    Raises
    ------
    TypeError
        If a leaf is not a space.
    ValueError
        If the structure has no leaves.
    """

    def __init__(self, structure: Any, spec: Any = None) -> None:
        from ._space import Space  # lazy: Space builds its tree in __init__

        if spec is not None:  # a product space that already flattened its factors
            self.spaces, self.spec = tuple(structure), spec
            return
        if isinstance(structure, Space):
            self.spaces, self.spec = (structure,), _LEAF
            return
        # Stop at spaces: a product space inside the structure is one leaf of it.
        spaces, self.spec = optree.tree_flatten(
            structure, is_leaf=lambda s: isinstance(s, Space), namespace="spacecore"
        )
        if not spaces:
            raise ValueError("A space tree needs at least one space.")
        for space in spaces:
            if not isinstance(space, Space):
                raise TypeError(f"A space tree has spaces as leaves, got {type(space).__name__}.")
        self.spaces = tuple(spaces)

    @property
    def is_leaf(self) -> bool:
        """Whether this is the one-leaf tree of an atomic space."""
        return self.spec.is_leaf()

    @property
    def arity(self) -> int:
        """Number of leaf spaces."""
        return len(self.spaces)

    def flatten(self, data: Any) -> tuple[Any, ...]:
        """Split ``data`` at the leaf spaces; each part is passed on whole, even if it is a tuple."""
        return tuple(self.spec.flatten_up_to(data))

    def unflatten(self, leaves: Any) -> Any:
        """Put one value per leaf space back into the structure."""
        return self.spec.unflatten(leaves)

    def map(self, fn: Callable[..., Any], *columns: Any) -> tuple[Any, ...]:
        """Return ``fn(space, *values)`` for each leaf space and its value in each column."""
        return tuple(fn(*row) for row in zip(self.spaces, *columns, strict=True))
