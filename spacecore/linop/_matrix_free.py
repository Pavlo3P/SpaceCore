"""Leaf operators defined by actions: identity, matrix-free, and the adjoint view."""

from __future__ import annotations

import math
import warnings
from typing import Any, Callable, cast

from ._base import LinOp, Domain, Codomain, _require_linop
from ._metric import _requires_euclidean_or_riesz
from .._checks import CheckLevel
from ..space.base import CoordinateSpace, InnerProductSpace
from ..space._capabilities import _CAP_BATCH, _CAP_COORDINATE, probe_element
from ..contextual import Context



#: Sentinel for "the caller did not mention ``euclidean_adjoint`` at all".
#: Passing ``False`` explicitly is an assertion that ``rapply`` already carries the
#: geometry, so it silences the advisory; omitting it means the question was never
#: considered, which is the only case worth warning about.
_ADJOINT_UNSPECIFIED = object()


class IdentityLinOp(LinOp[Domain, Domain]):
    r"""
    Lazy identity map on ``space``.

    Parameters
    ----------
    space : Space
        Domain and codomain.
    ctx : Context, str, or None, optional
        Backend context; resolved from ``space`` when omitted.
    check_level : {"none", "cheap", "standard", "strict"}, optional
        Validation level; the ambient default when omitted.
    """

    _fields = ("space:domain", "ctx")

    def _apply_core(self, x: Any) -> Any:
        return x

    _rapply_core = _apply_core

    def _vapply_core(self, xs: Any) -> Any:
        self._require(_CAP_BATCH, "IdentityLinOp.vapply")
        return xs

    _rvapply_core = _vapply_core

    def __init__(
        self,
        space: Domain,
        ctx: Context | str | None = None,
        check_level: CheckLevel | None = None,
    ) -> None:
        super().__init__(space, space, ctx, check_level=check_level)

    def to_dense(self) -> Any:
        """
        Return the dense tensor representation of this identity map.

        The returned array has shape ``self.codomain.shape + self.domain.shape``.
        """
        self._require(_CAP_COORDINATE, "IdentityLinOp.to_dense")
        # The identity matrix, reshaped to cod.shape + dom.shape.
        eye = self.ops.eye(math.prod(self.domain.shape), dtype=self.dtype)
        return self.ops.reshape(eye, tuple(self.codomain.shape) + tuple(self.domain.shape))

    def is_hermitian(self) -> bool:
        """
        Return whether this identity operator is Hermitian.

        Returns
        -------
        bool
            Always ``True``.
        """
        return True

    def _repr_body(self) -> str:
        from .._repr import describe_space

        return describe_space(self.domain)

class MatrixFreeLinOp(LinOp[Domain, Codomain]):
    """
    Linear operator given by raw-payload callbacks from ``dom`` to ``cod``.

    Supply the metric adjoint as ``rapply``, or pass ``None`` in that position
    and give the coordinate adjoint as ``euclidean_rapply``. For a forward-only
    map use ``MatrixFreeLinOp(apply, None, dom, cod)``. The same choice applies
    independently to batches.
    Supplying both forms of one action raises ``TypeError``. At ``strict``,
    construction probes the resolved scalar adjoint when available.

    Parameters
    ----------
    apply : callable
        Forward map ``apply(x)`` from ``dom`` to ``cod``.
    rapply : callable or None
        Adjoint from ``cod`` to ``dom`` in the declared inner products.
    dom : Space
        Domain.
    cod : Space
        Codomain.
    ctx : Context, str, or None, optional
        Backend context; inferred from ``dom`` and ``cod`` when omitted.
    vapply : callable or None, optional
        Batched forward map; ``vmap`` of ``apply`` by default.
    rvapply : callable or None, optional
        Batched metric adjoint. Defaults to mapping the resolved scalar adjoint.
    check_level : {"none", "cheap", "standard", "strict"}, optional
        Validation level, using the ambient default when omitted.
    euclidean_rapply, euclidean_rvapply : callable or None, optional
        Coordinate adjoints for one payload or a leading batch of payloads.
        SpaceCore applies the endpoint Riesz maps once.
    euclidean_adjoint : bool, optional
        For compatibility, ``True`` interprets both ``rapply`` and ``rvapply``
        as coordinate adjoints. Pass ``False`` to confirm metric callbacks and
        suppress the advisory on non-Euclidean coordinate spaces.
    hermitian : bool or None, optional
        Declared self-adjointness, returned by :meth:`is_hermitian` so solvers need
        no probe; ``None`` (the default) means unknown. At ``strict`` checks a
        declared ``True`` is probed once against ``rapply``.
    """

    # Rebuild from the original callbacks. A wrapped action would capture the old spaces.
    _fields = (
        "apply:apply_fn", "rapply:_metric_rapply", "dom:domain", "cod:codomain", "ctx",
        "vapply:vapply_fn", "rvapply:_metric_rvapply", "hermitian",
        "euclidean_rapply:_euclidean_rapply_core", "euclidean_rvapply:_euclidean_rvapply_core",
        "euclidean_adjoint:_legacy_flag",
    )
    # After normalization, the two unprefixed fields always carry metric actions.
    _legacy_flag = False

    @property
    def rapply_fn(self) -> Callable | None:
        """Return the resolved scalar callback, preserving a supplied metric callable."""
        return self._metric_rapply if self._euclidean_rapply_core is None else self._rapply_core

    @property
    def rvapply_fn(self) -> Callable | None:
        """Return the resolved batch callback or ``None`` for the vectorized fallback."""
        return self._metric_rvapply if self._euclidean_rvapply_core is None else self._rvapply_core

    def _apply_core(self, x: Any) -> Any:
        return self.apply_fn(x)

    # Capability requirements hold at every check level: an adjoint needs inner
    # products, a batch needs batchable spaces.
    def _rapply_core(self, y: Any) -> Any:
        self._require(InnerProductSpace, "MatrixFreeLinOp.rapply")
        return super()._rapply_core(y) if self._metric_rapply is None else self._metric_rapply(y)

    def _vapply_core(self, xs: Any) -> Any:
        # The supplied batched map, else the generic vmap fallback.
        self._require(_CAP_BATCH, "MatrixFreeLinOp.vapply")
        return super()._vapply_core(xs) if self.vapply_fn is None else self.vapply_fn(xs)

    def _rvapply_core(self, ys: Any) -> Any:
        self._require(InnerProductSpace, "MatrixFreeLinOp.rvapply")  # each row is a metric adjoint
        if self._metric_rvapply is None:
            return super()._rvapply_core(ys)
        self._require(_CAP_BATCH, "MatrixFreeLinOp.rvapply")
        return self._metric_rvapply(ys)

    def __init__(
        self,
        apply: Callable[[Any], Any],
        rapply: Callable[[Any], Any] | None,
        dom: Domain,
        cod: Codomain,
        ctx: Context | str | None = None,
        vapply: Callable[[Any], Any] | None = None,
        rvapply: Callable[[Any], Any] | None = None,
        check_level: CheckLevel | None = None,
        *,
        euclidean_rapply: Callable[[Any], Any] | None = None,
        euclidean_rvapply: Callable[[Any], Any] | None = None,
        euclidean_adjoint: bool | Any = _ADJOINT_UNSPECIFIED,
        hermitian: bool | None = None,
    ) -> None:
        if not callable(apply):
            raise TypeError(f"apply must be callable, got {type(apply).__name__}.")
        for name, fn in (("rapply", rapply), ("vapply", vapply), ("rvapply", rvapply),
                         ("euclidean_rapply", euclidean_rapply), ("euclidean_rvapply", euclidean_rvapply)):
            if fn is not None and not callable(fn):
                raise TypeError(f"{name} must be callable, got {type(fn).__name__}.")
        if euclidean_adjoint is True:
            if euclidean_rapply is not None or euclidean_rvapply is not None:
                raise TypeError("Use either euclidean_adjoint=True or explicit Euclidean callbacks.")
            euclidean_rapply, euclidean_rvapply = rapply, rvapply
            rapply = rvapply = None
        if rapply is not None and euclidean_rapply is not None:
            raise TypeError("Supply only one of rapply and euclidean_rapply.")
        if rvapply is not None and euclidean_rvapply is not None:
            raise TypeError("Supply only one of rvapply and euclidean_rvapply.")
        super().__init__(dom, cod, ctx, check_level=check_level)

        if euclidean_rapply is not None or euclidean_rvapply is not None:
            try:
                _requires_euclidean_or_riesz(
                    self.domain, self.codomain, "MatrixFreeLinOp / MatrixFreeLinOp.from_coordinate_adjoint"
                )
            except TypeError as exc:
                raise ValueError(str(exc)) from exc
        # Warn only on an original, unqualified metric declaration, never on a rebuild.
        elif (rapply is not None or rvapply is not None) and euclidean_adjoint is _ADJOINT_UNSPECIFIED:
            if all(isinstance(s, InnerProductSpace) for s in (self.dom, self.cod)) and any(
                isinstance(s, CoordinateSpace) and not s.is_euclidean for s in (self.dom, self.cod)
            ):
                name = "rapply" if rapply is not None else "rvapply"
                warnings.warn(
                    f"MatrixFreeLinOp stores `{name}` verbatim as the metric adjoint, but "
                    f"{'domain' if not self.domain.is_euclidean else 'codomain'} geometry is "
                    "non-Euclidean. Pass euclidean_adjoint=True for coordinate adjoints "
                    "or euclidean_adjoint=False to confirm metric adjoints.",
                    UserWarning,
                    stacklevel=2,
                )

        self.apply_fn, self.vapply_fn = apply, vapply
        self._metric_rapply, self._metric_rvapply = rapply, rvapply
        self._euclidean_rapply_core, self._euclidean_rvapply_core = euclidean_rapply, euclidean_rvapply
        self.hermitian = hermitian
        if self._checks_at_least("strict"):
            if self.rapply_fn is not None:
                self._check_adjoint_consistency()
            if hermitian:
                if self.rapply_fn is None:
                    raise ValueError("Checking hermitian=True requires a scalar adjoint.")
                self._check_declared_hermitian()

    def is_hermitian(self) -> bool | None:
        """Return the declared self-adjointness (``None`` when not declared)."""
        return self.hermitian

    def _check_declared_hermitian(self) -> None:
        """Probe a declared self-adjoint operator: ``apply`` and ``rapply`` must agree."""
        x = probe_element(self.domain, self.ops, self.dtype)
        if self.domain != self.codomain or (
            x is not None and not bool(self.ops.allclose(self.apply_fn(x), self._rapply_core(x)))
        ):
            raise ValueError("MatrixFreeLinOp declared hermitian=True, but apply and rapply differ.")

    def _check_adjoint_consistency(self) -> None:
        """Probe the declared adjoint identity on deterministic space elements."""
        # Dot test <A x, y> = <x, A* y> on deterministic probe vectors.
        if not all(
            isinstance(space, InnerProductSpace)
            for space in (self.domain, self.codomain)
        ):
            return

        x = probe_element(self.domain, self.ops, self.dtype)
        y = probe_element(self.codomain, self.ops, self.dtype)
        if x is None or y is None:
            # Neither coordinates nor ``ones``: the space cannot build a non-zero
            # element, so there is nothing to probe with. Construction-time
            # geometry warnings still apply.
            return

        try:
            ax = self.apply_fn(x)
            ahy = self._rapply_core(y)
            self.codomain._check_member(ax)
            self.domain._check_member(ahy)
            lhs = cast(Any, self.codomain)._inner_core(ax, y)
            rhs = cast(Any, self.domain)._inner_core(x, ahy)
            consistent = bool(self.ops.allclose(lhs, rhs))
        except Exception as exc:
            raise ValueError(
                "Strict matrix-free adjoint consistency check could not be completed."
            ) from exc
        if not consistent:
            raise ValueError(
                "Strict matrix-free adjoint consistency check failed: "
                "<A x, y> != <x, A* y> for the deterministic probe."
            )

    @classmethod
    def from_coordinate_adjoint(
        cls,
        apply: Callable[[Any], Any],
        coordinate_rapply: Callable[[Any], Any],
        dom: Domain,
        cod: Codomain,
        ctx: Context | str | None = None,
        vapply: Callable[[Any], Any] | None = None,
        coordinate_rvapply: Callable[[Any], Any] | None = None,
    ) -> MatrixFreeLinOp:
        r"""
        Build a matrix-free operator from a Euclidean coordinate adjoint.

        The metric adjoint uses the Riesz maps of the current endpoint spaces.
        A non-Euclidean space without usable Riesz maps is rejected.

        Parameters
        ----------
        apply : callable
            Forward map from ``dom`` to ``cod``.
        coordinate_rapply : callable
            Euclidean coordinate adjoint of ``apply``.
        dom, cod : Space
            Domain and codomain.
        ctx : Context, str, or None, optional
            Backend context.
        vapply : callable or None, optional
            Batched forward map.
        coordinate_rvapply : callable or None, optional
            Batched coordinate adjoint, wrapped the same way; ``vmap`` of the wrapped
            adjoint by default.
        """
        if not callable(coordinate_rapply):
            raise TypeError(f"coordinate_rapply must be callable, got {type(coordinate_rapply).__name__}.")
        return cls(
            apply, None, dom, cod, ctx, vapply,
            euclidean_rapply=coordinate_rapply, euclidean_rvapply=coordinate_rvapply,
        )

    def fuse(self, *, materialize: bool = False) -> LinOp:
        """Stay matrix-free unless ``materialize=True`` is requested (ADR-021/ADR-008).

        By default a matrix-free operator is never densified, so it returns
        itself. With ``materialize=True`` the caller explicitly opts into
        densification: the operator is probed into a dense tensor (via
        ``to_dense``, the basis sweep) and returned as a :class:`DenseLinOp`,
        letting an enclosing expression collapse to a single dense operator.
        """
        # Matrix-free stays lazy unless densifying was requested.
        if not materialize:
            return self
        from ._dense import DenseLinOp

        return DenseLinOp(self.to_dense(), self.domain, self.codomain, self.ctx)


class _AdjointViewLinOp(LinOp[Codomain, Domain]):
    """
    Adjoint view ``op.H``: ``apply`` is ``op.rapply`` and ``rapply`` is ``op.apply``; ``op.H.H is op``.

    Parameters
    ----------
    op : LinOp
        Operator whose adjoint is viewed.
    check_level : {"none", "cheap", "standard", "strict"}, optional
        Validation level; the ambient default when omitted.
    """

    _fields = ("op",)
    _dynamic = ("op",)

    def _apply_core(self, y: Any) -> Any:
        return self.op._rapply_core(y)

    def _rapply_core(self, x: Any) -> Any:
        return self.op._apply_core(x)

    def _vapply_core(self, ys: Any) -> Any:
        self._require(_CAP_BATCH, "_AdjointViewLinOp.vapply")
        return self.op._rvapply_core(ys)

    def _rvapply_core(self, xs: Any) -> Any:
        self._require(_CAP_BATCH, "_AdjointViewLinOp.rvapply")
        return self.op._vapply_core(xs)

    def __init__(
        self,
        op: LinOp[Domain, Codomain],
        check_level: CheckLevel | None = None,
    ) -> None:
        # The view swaps domain and codomain.
        op = _require_linop(op, "op")
        if check_level is None:
            check_level = op.check_level
        super().__init__(op.codomain, op.domain, op.ctx, check_level=check_level)
        self.op = op

    def fuse(self, *, materialize: bool = False) -> LinOp:
        """Fuse the wrapped operand; return the adjoint of the fused operator (ADR-021).

        ``A.H.fuse()`` is ``A.fuse().H`` — the inner expression is fused (e.g. a
        composition collapses to one dense operator) and the adjoint view wraps
        the result, which keeps the metric adjoint correct on any geometry. A
        matrix-free operand stays matrix-free under its adjoint (or is densified
        when ``materialize=True``).
        """
        return self.op.fuse(materialize=materialize).H

    @property
    def H(self) -> LinOp[Domain, Codomain]:
        """Original operator viewed as the adjoint of this adjoint view."""
        return self.op

    def _repr_class_name(self) -> str:
        """Present a clean public label for the private adjoint-view class."""
        return "AdjointLinOp"

    def _repr_body(self) -> str:
        return f"{self.op._short_repr()}.H"
