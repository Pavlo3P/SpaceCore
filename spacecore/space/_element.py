"""Elements of a space: a space plus one representation of a member of it.

An element is formal: it knows its space, it is checked against that space once,
at construction, and its arithmetic stays inside the space. The *representation*
is the subclass — :class:`DenseElement` stores the array, :class:`LowRankElement`
stores Hermitian factors — and each subclass names its own data fields.

Arithmetic runs through the same rule table as the operator algebra
(:mod:`spacecore.mapping`). A pair of representations with its own rule uses it
(``LowRank + LowRank`` concatenates factors); any other pair falls back to
``(Element, Element)``, which converts both to the space's own member (``densify``)
and adds in the space. A representation with no such member raises
``CapabilityError`` there instead of faking it. Element times element is not an
operation and raises ``TypeError``.
"""
from __future__ import annotations

from typing import Any, ClassVar

from .._errors import CapabilityError
from ..backend import PyTreeNode
from ..contextual import Context, ContextBound
from ..mapping import Algebraic, Scalar, register
from .checks import SpaceValidationError
from .concrete import HermitianSpace


class Element(Algebraic, PyTreeNode, ContextBound):
    """
    A member of ``space`` in one representation.

    The context and check level are the space's. Membership is checked once, by
    the public constructor; results of arithmetic are members by closure and are
    not re-checked. A subclass declares its data fields in ``_children``, and
    implements :meth:`densify` when it has a plain member form; otherwise it
    overrides :meth:`_check` and registers its own arithmetic rules.

    Parameters
    ----------
    space : Space
        The space this element belongs to.
    *data : Any
        The representation's data fields, in ``_children`` order.
    """

    _children: ClassVar[tuple[str, ...]] = ()
    __array_ufunc__ = None  # NumPy defers to our reflected overloads instead of unwrapping us.

    def __init__(self, space: Any, *data: Any) -> None:
        # Adopt the space's context and check level.
        (self.space,) = self._bind_context(space.ctx, space)
        # Store the representation's named fields in declared order.
        for name, value in zip(self._children, data, strict=True):
            setattr(self, name, value)
        # The single membership check an element ever gets.
        self._check()

    @classmethod
    def _make(cls, space: Any, *data: Any) -> Element:
        """Build without binding or checks: for results known to be members, and pytree rebuilds."""
        # Skip __init__: no context binding, no check.
        obj = object.__new__(cls)
        obj.space, obj._ctx, obj._check_level = space, space.ctx, space.check_level
        for name, value in zip(cls._children, data):
            setattr(obj, name, value)
        return obj

    def densify(self) -> Any:
        """Return the space's own member this element denotes.

        A dense array on coordinate spaces, the native object on a native space. Optional.
        """
        raise CapabilityError(
            f"{type(self).__name__} has no plain member form; register a rule for this operation."
        )

    def _check(self) -> None:
        """Raise unless this element is a member of its space; subclasses may check cheaper."""
        # Skip before building anything: check_level "none" must not pay for densify.
        if self.space.check_level == "none":
            return
        self.space.check_member(self.densify())

    def _scale(self, s: Any) -> Element:
        """Return ``s * self``; the default densifies. ``s`` is already checked admissible."""
        return DenseElement._make(self.space, self.space.scale(s, self.densify()))

    def _scaled(self, s: Any) -> Element:
        self.space.check_scalar(s)
        return self._scale(s)

    def tree_flatten(self):
        """Expose the data fields as children and the space as static data."""
        return tuple(getattr(self, name) for name in self._children), self.space

    @classmethod
    def tree_unflatten(cls, space, children):
        """Rebuild without checks: transforms pass tracers and placeholders."""
        return cls._make(space, *children)

    def _convert(self, new_ctx: Context) -> Element:
        ops = self.ops

        def move(a: Any) -> Any:
            # Real data stays real (e.g. LowRank eigenvalues in a complex space).
            real = not ops.is_complex_dtype(ops.get_dtype(a))
            dtype = new_ctx.ops.real_dtype(new_ctx.dtype) if real else new_ctx.dtype
            return new_ctx.ops.asarray(a, dtype=dtype)

        # Move every field, then rebuild on the converted space.
        data = (move(getattr(self, name)) for name in self._children)
        return self._make(self.space.convert(new_ctx), *data)

    def _repr_body(self) -> str:
        return self.space._space_descriptor()


class DenseElement(Element):
    """
    An element stored as one dense backend array.

    Parameters
    ----------
    space : Space
        The space this element belongs to.
    array : DenseArray
        The element's coordinates, as accepted by ``space.check_member``.
    """

    _children = ("array",)

    def __init__(self, space: Any, array: Any) -> None:
        super().__init__(space, array)

    def densify(self) -> Any:
        """Return the stored array."""
        return self.array


class LowRankElement(Element):
    """
    A Hermitian element ``U diag(d) U*`` stored as its factors.

    The caller must ensure that the Gram entries ``u_i* v_j`` of the factors are finite in the
    dtype, sums of products included: inner products and norms form ``U1* U2`` on JAX and
    Torch to supply gradients, so an overflowing column gives NaN even when its weight is
    zero. Rescale a column with nonzero weight (moving the scale into its weight) and drop a
    column whose weight is fixed at zero.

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
        if (self.space._checks_at_least("cheap") and not ops.is_tracing()
                and ops.is_complex_dtype(ops.get_dtype(d))):
            d = ops.real(d)
        return LowRankElement._make(self.space, self.U, d)


def _same_space(a: Element, b: Element) -> None:
    if a.space is not b.space and a.space != b.space:
        raise SpaceValidationError(f"Cannot combine elements of {a.space!r} and {b.space!r}.")


def _add(a: Element, b: Element) -> Element:
    _same_space(a, b)
    return DenseElement._make(a.space, a.space.add(a.densify(), b.densify()))


def _add_low_rank(a: LowRankElement, b: LowRankElement) -> Element:
    _same_space(a, b)
    cat = a.ops.concatenate
    return LowRankElement._make(a.space, cat((a.U, b.U), axis=-1), cat((a.d, b.d), axis=-1))


register("add", Element, Element, _add)
register("add", LowRankElement, LowRankElement, _add_low_rank)
register("mul", Scalar, Element, lambda s, x: x._scaled(s))
register("mul", Element, Scalar, lambda x, s: x._scaled(s))
