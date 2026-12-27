"""The low-rank representation of a Hermitian element; :class:`Element` itself is in ``base``."""
from __future__ import annotations

from typing import Any

from ..mapping import register
from .base._element import DenseElement, Element, _same_space
from .checks import SpaceValidationError
from .concrete import HermitianSpace


class LowRankElement(Element):
    """
    A Hermitian element ``U diag(d) U*`` stored as its factors.

    Inner products, norms and traces weight each factor before multiplying, as in
    ``(U1 D1)* U2``, so a huge column with a small weight is fine. Only a weighted product
    ``d_i u_i* v_j`` that itself overflows the dtype gives inf or NaN.

    Parameters
    ----------
    space : HermitianSpace
        The Hermitian space; ``U`` has ``space.n`` rows.
    U : DenseArray
        Factor of shape ``(n, r)``.
    d : DenseArray
        Real weights of shape ``(r,)``.
    """

    _children = ("U", "d")

    def __init__(self, space: Any, U: Any, d: Any) -> None:
        super().__init__(space, U, d)

    def densify(self) -> Any:
        """Return ``U diag(d) U*`` as a dense array."""
        return self.space.from_spectrum(self.d, self.U)  # symmetrizes away the ULP skew

    def _check(self) -> None:
        # ponytail: only HermitianSpace has a spectral low-rank form; widen when a second space does.
        space, ops = self.space, self.space.ops
        # U diag(d) U* only means a member of a Hermitian space.
        if not isinstance(space, HermitianSpace):
            raise SpaceValidationError(f"LowRankElement needs a HermitianSpace, got {space!r}.")
        if not space._checks_at_least("cheap"):
            return
        # Cheap checks: factor shapes fit, and d is real.
        if not ops.is_dense(self.U) or not ops.is_dense(self.d):
            raise SpaceValidationError(f"LowRankElement factors must be dense {ops.family} arrays.")
        if (len(self.U.shape) != 2 or self.U.shape[0] != space.n
                or tuple(self.d.shape) != (self.U.shape[1],)):
            raise SpaceValidationError(
                f"Factors U{tuple(self.U.shape)}, d{tuple(self.d.shape)} do not fit {space!r}."
            )
        if space.field == "real" and ops.is_complex_dtype(ops.get_dtype(self.U)):
            raise SpaceValidationError("LowRankElement needs real factors U in a real matrix space.")
        if ops.is_complex_dtype(ops.get_dtype(self.d)):
            raise SpaceValidationError("LowRankElement weights d must be real.")
        # Real d makes U diag(d) U* Hermitian by construction; strict still checks the matrix.
        if space._checks_at_least("strict"):
            self.densify()

    def _scale(self, s: Any) -> Element:
        d, ops = s * self.d, self.ops
        # Only a concrete multiplier the scalar check has seen is proven real; drop the
        # zero imaginary part of its complex dtype. Unchecked or traced ones are not coerced.
        if (self.space._checks_at_least("cheap") and ops._readable(s)
                and ops.is_complex_dtype(ops.get_dtype(d))):
            d = ops.real(d)
        return LowRankElement._make(self.space, self.U, d)


def _add_low_rank(a: LowRankElement, b: LowRankElement) -> Element:
    _same_space(a, b)
    cat = a.ops.concatenate
    return LowRankElement._make(a.space, cat((a.U, b.U), axis=-1), cat((a.d, b.d), axis=-1))


register("add", LowRankElement, LowRankElement, _add_low_rank)

__all__ = ["DenseElement", "Element", "LowRankElement"]
