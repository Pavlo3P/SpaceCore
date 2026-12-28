"""An element of a space: the space, and the payload that space's cores work on."""
from __future__ import annotations

from typing import Any

from ...backend import PyTreeNode
from ...contextual import Context
from ...mapping import Algebraic, Scalar, register


class Element(Algebraic, PyTreeNode):
    """
    A member of ``space``.

    An element holds data and refers to its space for every operation: ``x + y`` is
    ``x.space.add(x, y)`` and ``a * x`` is ``x.space.scale(a, x)``. Build one with
    ``space.element(data)``, which checks membership. This constructor does not check.

    Parameters
    ----------
    space : Space
        The space this element belongs to.
    payload : Any
        The data the space's cores take: a backend array on a dense space, a
        ``Factors`` record for a low-rank Hermitian matrix, one payload per leaf on a
        product space.
    """

    __slots__ = ("space", "payload")
    __array_ufunc__ = None  # NumPy defers to our reflected overloads instead of unwrapping us.

    def __init__(self, space: Any, payload: Any) -> None:
        self.space, self.payload = space, payload

    @property
    def ctx(self) -> Context:
        """Return the context of this element's space."""
        return self.space.ctx

    @property
    def value(self) -> Any:
        """The data in the form ``space.element`` takes it."""
        return self.space._value(self.payload)

    def __getitem__(self, key: Any) -> Any:
        """Return the part of :attr:`value` at ``key``, e.g. ``x["u"]`` on a product space."""
        return self.value[key]

    def __truediv__(self, s: Any) -> Element:
        """Return ``(1 / s) * self``."""
        return (1 / s) * self

    def __repr__(self) -> str:
        from ..._repr import summarize_value

        return f"Element({self.space._space_descriptor()}, {summarize_value(self.payload)})"

    def tree_flatten(self):
        """Expose the payload to backend transforms; the space is static."""
        return (self.payload,), self.space

    @classmethod
    def tree_unflatten(cls, space, children):
        """Rebuild without checks: transforms pass tracers and placeholders."""
        return cls(space, children[0])


register("add", Element, Element, lambda a, b: a.space.add(a, b))
register("mul", Scalar, Element, lambda s, x: x.space.scale(s, x))
register("mul", Element, Scalar, lambda x, s: x.space.scale(s, x))
