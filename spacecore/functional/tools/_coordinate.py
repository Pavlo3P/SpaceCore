"""
Base for coordinate-defined functionals: value plus Euclidean coordinate gradient.

:class:`_CoordinateFunctional` turns the coordinate gradient into the Riesz gradient
``domain.riesz_inverse(d phi / d x)`` once. That is the one guard against pairing a
Euclidean gradient with a non-Euclidean metric (ADR-010, ADR-019).
Beck, *First-Order Methods in Optimization*, Remark 3.32; for complex real-valued
objectives use ``DF[h] = Re(g^H R h)`` to obtain the same ``R^{-1}`` conversion.
"""
from __future__ import annotations

from typing import Any, cast

from .._base import Domain, Functional
from ..._batching import _leading_batch_size, _warn_vmap_fallback_once


def _scaled_lp(ops: Any, radius: Any, p: float) -> tuple[Any, Any, Any]:
    """Evaluate on radii scaled to [0, 1] so the powers cannot overflow."""
    scale = ops.max(radius)
    scaled = radius / ops.where((scale > 0) & ops.isfinite(scale), scale, ops.ones_like(scale))
    scaled_norm = ops.sum(scaled ** p) ** (1.0 / p)
    return scale, scaled, scaled_norm


def lp_value(ops: Any, vec: Any, p: float) -> Any:
    """Return the finite-order coordinate norm."""
    radius = ops.abs(vec)
    if p == 1 or 0 in vec.shape:
        return ops.sum(radius)
    scale, _, scaled_norm = _scaled_lp(ops, radius, p)
    return scale * scaled_norm


def lp_coordinate_grad(ops: Any, vec: Any, p: float) -> Any:
    """Compute the degree-zero subgradient on scaled coordinates."""
    phase = ops.sign(vec)
    if p == 1 or 0 in vec.shape:
        return phase
    _, scaled, scaled_norm = _scaled_lp(ops, ops.abs(vec), p)
    safe = ops.where(scaled_norm > 0, scaled_norm, ops.ones_like(scaled_norm))
    return phase * (scaled / safe) ** (p - 1.0)


class _CoordinateFunctional(Functional[Domain]):
    r"""
    Base for functionals defined by a coordinatewise scalar formula.

    Subclasses implement the scalar :meth:`_value_core` and the Euclidean coordinate
    gradient :meth:`_coordinate_grad` (the array of partials ``d phi / d x_i``).
    This base Riesz-corrects that coordinate gradient with
    ``domain.riesz_inverse`` so :meth:`grad` is the metric gradient required by
    ADR-010 on any geometry (identity on a Euclidean space, division by the
    weights on a diagonal metric, ``G^{-1}`` in general).
    """

    def _grad_core(self, x: Any) -> Any:
        """Return the Riesz gradient under the domain geometry."""
        return cast(Any, self.domain)._riesz_inverse_core(self._coordinate_grad(x))

    def _vgrad_core(self, xs: Any) -> Any:
        """Return the gradient core evaluated independently over a leading batch axis."""
        _warn_vmap_fallback_once(self, "vgrad", _leading_batch_size(self.domain, xs))
        return self.ops.vmap(self._grad_core, in_axes=0, out_axes=0)(xs)

    def _differential_core(self, x: Any) -> Any:
        """Return the coordinate partials directly; they are the differential covector."""
        return self._coordinate_grad(x)

    def _coordinate_grad(self, x: Any) -> Any:
        """Return the Euclidean coordinate gradient ``d phi / d x_i``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not define _coordinate_grad."
        )
