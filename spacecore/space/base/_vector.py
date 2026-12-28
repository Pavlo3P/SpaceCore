from __future__ import annotations

from abc import abstractmethod
from typing import Any

from ..._checks import checked_method
from ._space import Space


class VectorSpace(Space):
    """
    Abstract vector-space capability: linear operations only.

    A family implements the check-free cores ``_add_core`` and ``_scale_core``;
    the public ``add`` and ``scale`` wrap them with membership checks.

    Parameters
    ----------
    ctx : Context, str, or None, optional
        Context specification used for elements and validation checks.
    check_level : {"none", "cheap", "standard", "strict"}, optional
        Validation level; the ambient default when omitted.
    """

    def zeros(self) -> Any:
        """Return the additive identity."""
        return self._wrap(self._zeros_core())

    def ones(self) -> Any:
        """Return the all-ones element, on a space that implements ``_ones_core``."""
        return self._wrap(self._ones_core())

    @abstractmethod
    def _zeros_core(self) -> Any:
        """Return the additive identity as the cores take it."""

    @abstractmethod
    def _add_core(self, x: Any, y: Any) -> Any:
        """Return x + y without membership checks."""

    @abstractmethod
    def _scale_core(self, a: Any, x: Any) -> Any:
        """Return a * x without membership checks."""

    @checked_method(in_space="self", out_space="self", check_out=False, arg_positions=(0, 1))
    def add(self, x: Any, y: Any) -> Any:
        """Return x + y."""
        return self._add_core(x, y)

    # A backend scalar can promote the result dtype, so scale and axpy need output checks.
    @checked_method(in_space="self", out_space="self", arg_positions=(1,))
    def scale(self, a: Any, x: Any) -> Any:
        """Return a * x; a multiplier that provably leaves the space is rejected."""
        self.check_scalar(a)
        return self._scale_core(a, x)

    @checked_method(in_space="self", out_space="self", arg_positions=(1, 2))
    def axpy(self, a: Any, x: Any, y: Any) -> Any:
        """Return a*x + y."""
        self.check_scalar(a)
        return self._axpy_core(a, x, y)

    def _axpy_core(self, a: Any, x: Any, y: Any) -> Any:
        """Return a*x + y without membership checks."""
        return self._add_core(self._scale_core(a, x), y)

    def _add_batch_core(self, x: Any, y: Any) -> Any:
        """Add two leading-axis batches copy by copy."""
        return self.ops.vmap(self._add_core, in_axes=(0, 0), out_axes=0)(x, y)

    def _scale_batch_core(self, a: Any, x: Any) -> Any:
        """Scale every copy of a leading-axis batch by ``a``."""
        return self.ops.vmap(lambda xi: self._scale_core(a, xi), in_axes=0, out_axes=0)(x)

    def stacked(self, count: int) -> "VectorSpace":
        """Return the space of ``count`` elements along a leading axis of every leaf.

        Its algebra and inner product are this space's, mapped over the copies; coordinate
        and tree spaces override this with their dense stacks.
        """
        from ..concrete._stacked import _stack_elements

        return _stack_elements(self, count)
