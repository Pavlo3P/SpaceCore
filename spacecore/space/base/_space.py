from __future__ import annotations

from typing import Any, ClassVar, Literal

import optree

from ..._checks import CheckLevel, check_level_at_least, checked_method
from ...mapping._lazy_algebra import is_recognizably_nonreal, is_scalar_like
from ...contextual import ContextBound
from ..._repr import field_symbol
from ...contextual import Context
from ..checks import SpaceCheck, SpaceValidationError, _run_checks
from ._element import Element
from ._tree import SpaceTree


class Space(ContextBound):
    """
    General space capability: context ownership and membership checks.

    Parameters
    ----------
    ctx : Context, str, or None, optional
        Context specification used for elements and validation checks.
    check_level : {"none", "cheap", "standard", "strict"}, optional
        Validation level; the ambient default when omitted.
    """

    checks: ClassVar[tuple[SpaceCheck, ...]] = ()

    def __init__(
        self,
        ctx: Context | str | None = None,
        check_level: CheckLevel | None = None,
    ) -> None:
        super().__init__(ctx, check_level=check_level)
        # Spaces hold floating data; a complex scalar field needs complex storage.
        if not self.ops.xp.isdtype(self.dtype, ("real floating", "complex floating")):
            raise TypeError("Spaces require floating storage, not integer or Boolean dtype.")
        if self.scalar_field == "complex" and not self.ops.is_complex_dtype(self.dtype):
            raise TypeError("A complex scalar field requires complex floating storage.")
        # Lazy caches. Populated on first call to member_checks() /
        # _checks_for_level() and reused for every subsequent membership
        # validation. Spaces are immutable after construction (`convert`
        # returns a fresh instance), so caching the MRO-walked check list
        # is safe.
        self._cached_member_checks: tuple[SpaceCheck, ...] | None = None
        self._cached_checks_by_level: dict[CheckLevel, tuple[SpaceCheck, ...]] = {}
        self._tree = self._space_tree()
        self._stacks: dict[int, Space] = {}  # stacked(N) per batch size seen: building one costs far more than a batched call

    def _space_tree(self) -> SpaceTree:
        """Return this space's structure: one leaf, itself, unless it is a product."""
        return SpaceTree(self)

    def element(self, data: Any) -> Element:
        """Return ``data`` as an element of this space, checked at this space's level."""
        payload = self._payload(data)
        self.check_member(payload)
        return self._wrap(payload)  # a scalar field keeps its scalars raw

    def _payload(self, data: Any) -> Any:
        """Turn user data into what the cores take; a family with several representations picks one here."""
        return data

    def _value(self, payload: Any) -> Any:
        """Inverse of :meth:`_payload`: the data as the user passes it."""
        return payload

    @checked_method(in_space="self")
    def convert_element(self, x: Any, new_ctx: Any = None) -> Any:
        """Return the element in ``self.convert(new_ctx)``; a factored or tree member keeps its form."""
        target = self.convert(new_ctx)
        return target._wrap(self._convert_payload(x, target))

    def _convert_payload(self, payload: Any, target: "Space") -> Any:
        """Return ``payload`` as stored data of ``target``, this space on another context."""
        # A native member may be a registered container of arrays.
        return optree.tree_map(target.ctx.asarray, payload, namespace="spacecore")

    def _wrap(self, payload: Any) -> Element:
        """Return a core's result as an element, without checks."""
        return Element(self, payload)

    def _wrap_batch(self, payload: Any, count: int, level: CheckLevel) -> Element:
        """Return a batched core's result as an element of ``self.stacked(count)``, checked against that stack."""
        stack = self._stacks.get(count)
        if stack is None:
            stack = self.stacked(count)
            if not self.ops.is_tracing():  # a trace must not write to the space
                self._stacks[count] = stack
        if level != "none":
            stack._check_member(payload)
        return stack._wrap(payload)

    def _is_stack_of(self, other: Any) -> bool:
        """Whether ``other`` is ``self.stacked(N)`` for some ``N``."""
        return getattr(other, "base", None) == self

    def _unwrap(self, x: Element, check: bool | None = None, batched: bool = False) -> Any:
        """Return the payload of ``x``; with checks on, ``x`` must be an element of this space or, batched, of a stack of it."""
        if (self.check_level != "none") if check is None else check:
            owner = getattr(x, "space", None) if isinstance(x, Element) else None
            if owner is None or not (self._is_stack_of(owner) if batched else owner is self or owner == self):
                kind = "a stack of " if batched else ""
                raise SpaceValidationError(f"Expected an element of {kind}{self!r}, got {x!r}.")
        return x.payload

    #: Scalar field this space is closed under, when that is *narrower* than the
    #: field implied by the dtype. ``None`` (the default) means "same as
    #: :attr:`field`" — the common case, where entries and scalars agree.
    #: Subclasses override it with a literal; see :attr:`scalar_field`.
    declared_scalar_field: ClassVar[Literal["real", "complex"] | None] = None

    @property
    def field(self) -> Literal["real", "complex"]:
        """Return the field the *entries* live in, derived from the context dtype.

        ``Context.dtype`` controls array representation. This property records
        only whether those entries are real or complex.

        This is a fact about representation, and it is **not** always the field
        of scalars the space is a vector space over — see :attr:`scalar_field`.
        Equality and repr use this one: a real-dtype and a complex-dtype space
        of the same shape are different spaces regardless of what they are
        closed under.
        """
        return "complex" if self.ops.is_complex_dtype(self.dtype) else "real"

    @property
    def scalar_field(self) -> Literal["real", "complex"]:
        """Return the field of scalars this space is closed under.

        Defaults to :attr:`field` — entries and scalars agree for coordinate
        spaces. A subclass whose structure survives only real scaling declares
        otherwise via :attr:`declared_scalar_field`: the complex Hermitian
        matrices have complex entries but form a **real** vector space, because
        ``i·H`` is anti-Hermitian for Hermitian ``H``.

        Declared, never inferred. The dtype cannot imply this — it is a property
        of the structure the space enforces, not of how elements are stored.
        """
        return self.declared_scalar_field or self.field

    def _check_scalar(self, a: Any) -> None:
        """Raise if ``a`` is not an admissible multiplier for this space."""
        # Only a provably non-real scalar is rejected, so traced scalars pass.
        if self.scalar_field == "real" and is_recognizably_nonreal(a):
            raise SpaceValidationError(
                f"{self._space_descriptor()} is a vector space over ℝ, so scaling by "
                f"the non-real scalar {a!r} leaves the space. Multiply the underlying "
                "array directly if you intend to exit this space."
            )

    def check_scalar(self, a: Any) -> None:
        """Raise if ``a`` is not an admissible multiplier, unless checks are off.

        A traced tensor has no value to inspect. A concrete Python multiplier can
        still be checked during tracing when the trace cap permits it.
        """
        # The level already carries the trace cap; a traced tensor has no value to read.
        if self._checks_at_least("cheap"):
            if not is_scalar_like(a):
                raise SpaceValidationError("Expected a scalar multiplier.")
            if self.ops._readable(a):
                self._check_scalar(a)

    def __eq__(self, other: Any) -> bool:
        # Tier 1: backend compatibility (type + ops family + dtype, ignoring
        # check_level). Tier 2/3: per-subclass algebraic comparison.
        if not self.same_math(other):
            return NotImplemented
        return self._eq_algebra(other)

    def __hash__(self) -> int:
        # Only what equality also requires: equal spaces share type, backend, dtype and
        # shape. Geometry weights compare numerically, so they cannot enter the hash.
        if not hasattr(self, "_ctx"):
            return object.__hash__(self)  # not yet bound (e.g. hashed while torch traces __init__)
        return hash((type(self), self.ops.family, str(self.dtype), getattr(self, "shape", None)))

    def _eq_algebra(self, other: Any) -> bool:
        """Algebraic-equality comparison, run only after the backend gate passes.

        Subclasses extend this via ``super()._eq_algebra(other) and ...`` so each
        adds its own structural/numerical checks. The base contributes the scalar
        field (real vs complex): two spaces over different fields are never equal.
        """
        return self.field == other.field

    def _field_symbol(self) -> str:
        """Return the scalar-field glyph (``ℝ``/``ℂ``) for this space."""
        try:
            return field_symbol(self.field)
        except Exception:
            return "?"

    def _space_descriptor(self) -> str:
        """Return a compact math descriptor used in reprs and operator arrows.

        The base descriptor is just the scalar-field glyph; coordinate,
        Hermitian, stacked, and tree spaces refine it with shape/structure.
        """
        return self._field_symbol()

    def _repr_body(self) -> str:
        return self._space_descriptor()

    def member_checks(self) -> tuple[SpaceCheck, ...]:
        """Return every ``SpaceCheck`` this instance must satisfy.

        Walks the MRO and collects ``checks`` class attributes plus any
        instance-state-driven ``_local_checks`` factories. The result is
        cached on first access because spaces are immutable post-init.
        Subclasses that depend on mutable state (none in 0.4.0) must
        clear ``self._cached_member_checks`` themselves.
        """
        # Computed once: spaces are immutable after construction.
        cached = self._cached_member_checks
        if cached is not None:
            return cached
        checks: list[SpaceCheck] = []
        # Base classes first: each contributes its class checks and instance checks.
        for klass in reversed(type(self).__mro__):
            checks.extend(klass.__dict__.get("checks", ()))
            local_checks = klass.__dict__.get("_local_checks")
            if local_checks is not None:
                checks.extend(local_checks(self))
        return self.ops._cache(vars(self), "_cached_member_checks", tuple(checks))

    def _checks_for_level(self, level: CheckLevel) -> tuple[SpaceCheck, ...]:
        """Return the subset of ``member_checks`` that apply at ``level``.

        Cached per level. This is the hot-path validator used by
        ``_check_member`` and ``_run_checks``; precomputing it removes
        per-call MRO walks and per-check ``minimum_level`` comparisons.
        """
        # Filter the checks this level runs, once per level.
        cached = self._cached_checks_by_level.get(level)
        if cached is not None:
            return cached
        return self.ops._cache(self._cached_checks_by_level, level, tuple(
            check for check in self.member_checks()
            if check_level_at_least(level, check.minimum_level)
        ))

    def _check_member(self, x: Any) -> None:
        """Raise if ``x`` is not a valid element of this space."""
        _run_checks(self, x, allow_leading=False)

    def check_member(self, x: Any) -> None:
        if self.check_level != "none":
            self._check_member(x)
