from __future__ import annotations

import warnings
from math import prod
from typing import Any, Generic, TypeVar

from .._batching import _batched_zeros, _leading_batch_size, _warn_vmap_fallback_once
from .._errors import CapabilityError
from .._checks import CheckLevel
from .._checks import checked_method
from ..space._capabilities import _CAP_BATCH, _CAP_COORDINATE, require
from ..space import VectorSpace, RealField
from ..contextual import Context
from ..mapping import Mapping
from ._metric import _requires_euclidean_or_riesz, metric_rapply, metric_rvapply

Domain = TypeVar("Domain", bound=VectorSpace)
Codomain = TypeVar("Codomain", bound=VectorSpace)


class LinOp(Mapping, Generic[Domain, Codomain]):
    r"""
    A linear map from ``dom`` to ``cod`` defined by a raw-payload ``_apply_core``.

    Supply ``_rapply_core`` for the declared inner products or
    ``_euclidean_rapply_core`` for the coordinate adjoint. For a leading batch
    axis, choose ``_rvapply_core`` or ``_euclidean_rvapply_core`` independently.
    Defining both forms of the same action raises ``TypeError``. Without a
    batch hook the operator vectorizes the resolved scalar adjoint.

    ``rapply`` is the Hilbert-space adjoint in each space's own inner product,
    :math:`\langle A x, y\rangle_Y = \langle x, A^* y\rangle_X`, not the coordinate
    transpose. In orthonormal bases it is the conjugate transpose (Trefethen & Bau,
    *Numerical Linear Algebra*, Lecture 2, pp. 11-12); in general coordinates it is
    :math:`R_X^{-1} A^\dagger R_Y`, derived in
    :func:`~spacecore.linop._metric.metric_rapply`.
    Adjoint products reverse order (Trefethen & Bau, *Numerical Linear Algebra*,
    Eq. (2.4)); inserting Gram factors cancels the intermediate metric.

    Parameters
    ----------
    dom : Space
        Domain ``X``.
    cod : Space
        Codomain ``Y``.
    ctx : Context, str, or None, optional
        Backend context; resolved from ``dom`` and ``cod`` when omitted.
    check_level : {"none", "cheap", "standard", "strict"}, optional
        Validation level; the ambient default when omitted.

    Examples
    --------
    Use a concrete dense operator as a :class:`LinOp`.

    >>> import numpy as np
    >>> import spacecore as sc
    >>> ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
    >>> X = sc.DenseCoordinateSpace((2,), ctx)
    >>> A = sc.DenseLinOp(ctx.asarray([[1.0, 0.0], [0.0, 2.0]]), X, X, ctx)
    >>> A.apply(X.element(ctx.asarray([3.0, 4.0]))).value
    array([3., 8.])
    """

    # Optional raw coordinate actions. Matrix-free instances can supply them as callbacks.
    _euclidean_rapply_core: Any = None
    _euclidean_rvapply_core: Any = None

    def __init_subclass__(cls, **kwargs: Any) -> None:
        # Check inherited hooks too, before registering a new pytree class.
        for action in ("rapply", "rvapply"):
            metric, coordinate = f"_{action}_core", f"_euclidean_{action}_core"
            if getattr(cls, coordinate) is not None and getattr(cls, metric) is not getattr(LinOp, metric):
                raise TypeError(f"{cls.__name__} must supply only one of {metric} and {coordinate}.")
        super().__init_subclass__(**kwargs)

    def __init__(
        self,
        dom: Domain,
        cod: Codomain,
        ctx: Context | str | None = None,
        check_level: CheckLevel | None = None,
    ):
        # Scalar-valued maps are Functionals, not LinOps (ADR-010).
        if isinstance(cod, RealField):
            raise TypeError(
                "LinOp codomain cannot be a RealField (ADR-010); use Functional "
                "for scalar-valued maps and Riesz gradients."
            )
        self.dom, self.cod = self._bind_context(ctx, dom, cod, check_level=check_level)
        if self._euclidean_rapply_core is not None or self._euclidean_rvapply_core is not None:
            _requires_euclidean_or_riesz(self.dom, self.cod, type(self).__name__)

    def _init_map(self, domain: Any, codomain: Any, ctx: Any, check_level: Any) -> None:
        """Bind a node of this family (the hook the shared lazy nodes in ``mapping`` call)."""
        LinOp.__init__(self, domain, codomain, ctx, check_level=check_level)

    @property
    def domain(self) -> Domain:
        """Domain space of this linear operator."""
        return self.dom

    @property
    def codomain(self) -> Codomain:
        """Codomain space of this linear operator."""
        return self.cod

    @property
    def A(self) -> Any:
        """
        Native numerical representation of this operator.

        Concrete subclasses may choose the representation that best matches
        their storage model: for example, dense operators return a dense array
        while sparse operators return their sparse matrix. Matrix-free or lazy
        operators generally do not have such a representation and should leave
        this property unimplemented. Use :meth:`to_dense` when a dense tensor
        materialization is explicitly required.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not define a native numerical representation."
        )

    @checked_method(in_space="domain", out_space="codomain")
    def apply(self, x: Any) -> Any:
        """Apply the forward map to an element of ``self.domain``."""
        return self._apply_core(x)

    @checked_method(in_space="codomain", out_space="domain")
    def rapply(self, y: Any) -> Any:
        r"""Apply the adjoint map to an element of ``self.codomain``.

        This is the **Hilbert-space adjoint** ``A^#``, defined by
        ``<Ax, y>_Y = <x, A^# y>_X``. Trefethen & Bau, *Numerical Linear Algebra*,
        Lecture 2, pp. 11-12, gives the conjugate transpose in orthonormal coordinates;
        :func:`spacecore.linop._metric.metric_rapply` derives the Gram-matrix form.
        The dual map sends a linear functional ``phi`` to ``phi o A``; writing
        ``phi(y) = b^T y`` gives dual coordinates ``A^T b``, even over the complex field.
        """
        return self._rapply_core(y)

    def _require(self, capability: Any, name: str) -> None:
        """Raise unless both endpoint spaces provide ``capability``."""
        require(self.domain, capability, name)
        require(self.codomain, capability, name)

    # Subclasses implement the check-free cores, which the checked public methods
    # call; a subclass may not override the public methods (see install_public_checks).
    def _apply_core(self, x: Any) -> Any:
        raise NotImplementedError(f"{type(self).__name__} does not define _apply_core.")

    def _rapply_core(self, y: Any) -> Any:
        if self._euclidean_rapply_core is None:
            raise NotImplementedError(
                f"{type(self).__name__} defines neither _rapply_core nor _euclidean_rapply_core."
            )
        return metric_rapply(self.dom, self.cod, self._euclidean_rapply_core, y)

    def _vapply_core(self, xs: Any) -> Any:
        # Generic batching: vmap the single-element apply over the leading axis.
        self._require(_CAP_BATCH, "LinOp.vapply")
        size = _leading_batch_size(self.domain, xs, require_axis=True)
        # An empty batch has a known target representation even on eager backends.
        if size == 0:
            return _batched_zeros(self.codomain, (0,))
        _warn_vmap_fallback_once(self, "vapply", size)
        return self.ops.vmap(self._apply_core, in_axes=0, out_axes=0)(xs)

    def _rvapply_core(self, ys: Any) -> Any:
        self._require(_CAP_BATCH, "LinOp.rvapply")
        if self._euclidean_rvapply_core is not None:
            return metric_rvapply(self.dom, self.cod, self._euclidean_rvapply_core, ys)
        size = _leading_batch_size(self.codomain, ys, require_axis=True)
        if size == 0:
            return _batched_zeros(self.domain, (0,))
        _warn_vmap_fallback_once(self, "rvapply", size)
        return self.ops.vmap(self._rapply_core, in_axes=0, out_axes=0)(ys)

    def __call__(self, x: Any) -> Any:
        """Apply this linear operator to ``x``."""
        return self.apply(x)

    def adjoint_apply(self, y: Any) -> Any:
        """Apply the adjoint of this linear operator to ``y``.

        Spelled-out alias for the inner-product adjoint :meth:`rapply`.
        """
        return self.rapply(y)

    def is_hermitian(self) -> bool | None:
        """
        Return whether this operator is structurally Hermitian when known.

        Returns
        -------
        bool | None
            ``True`` or ``False`` when the subclass can verify the structure
            cheaply, otherwise ``None`` for unknown or matrix-free operators.
        """
        return None

    @checked_method(in_space="domain", out_space="codomain", in_batched=True, out_batched=True)
    def vapply(self, xs: Any) -> Any:
        """Map a block in ``domain.stacked(N)`` to its images in ``codomain.stacked(N)``."""
        return self._vapply_core(xs)

    @checked_method(in_space="codomain", out_space="domain", in_batched=True, out_batched=True)
    def rvapply(self, ys: Any) -> Any:
        """Map a block in ``codomain.stacked(N)`` into ``domain.stacked(N)`` with the metric adjoint."""
        return self._rvapply_core(ys)

    @property
    def H(self) -> LinOp:
        r"""Hermitian-adjoint view of this linear operator.

        Returns
        -------
        LinOp
            Adjoint view satisfying
            :math:`\langle A x, y\rangle_Y = \langle x, A^* y\rangle_X`.
        """
        from ._matrix_free import _AdjointViewLinOp

        # Build the adjoint view once and cache it, so A.H is A.H. Not while tracing:
        # torch.compile rejects an attribute write inside a loop body, and a view is cheap.
        view = getattr(self, "_adjoint_view", None)
        if view is None:
            view = self.ops._cache(vars(self), "_adjoint_view", _AdjointViewLinOp(self))
        return view

    def adjoint(self) -> LinOp:
        """Return the Hermitian-adjoint view of this linear operator."""
        return self.H

    def fuse(self, *, materialize: bool = False) -> LinOp:
        r"""
        Return an equivalent operator with dense sub-expressions multiplied out (ADR-021).

        Each maximal run of dense operators becomes one :class:`DenseLinOp`; other leaves
        stay lazy. The result equals ``self`` up to rounding. A leaf returns itself.

        Parameters
        ----------
        materialize : bool, optional
            Also densify matrix-free operands, which may be costly; by default they stay lazy.

        Returns
        -------
        LinOp
            The fused operator.
        """
        return self

    def to_dense(self) -> Any:
        """
        Materialize this operator as a dense backend array.

        The returned array has shape ``self.codomain.shape + self.domain.shape``.
        The default implementation is intended for small problems, debugging,
        and tests. It materializes the full coordinate matrix, so subclasses
        that already store a dense or sparse matrix should override this method
        for efficiency.
        """
        self._require(_CAP_COORDINATE, "LinOp.to_dense")
        return self.ops.reshape(
            self.to_matrix(), tuple(self.codomain.shape) + tuple(self.domain.shape)
        )

    def to_sparse(self):
        raise NotImplementedError(f"{type(self).__name__} does not define sparse materialization.")

    def to_matrix(self) -> Any:
        """
        Materialize this operator as a 2D dense coordinate matrix.

        The returned array has shape
        ``(prod(self.codomain.shape), prod(self.domain.shape))``. The default
        implementation applies the map to coordinate basis probes. Hermitian
        coordinates use additional imaginary probes so that unflattening the
        matrix product reproduces the action on every domain element. A real-linear
        action that cannot be encoded this way raises ``CapabilityError`` (under
        tracing, unrepresentable columns contain NaNs). If a space cannot batch-flatten or batch-unflatten
        its representation, it falls back to a safe Python loop. This method is
        for small/testing use; concrete storage-backed subclasses should
        override it when they can expose a matrix directly.
        """
        self._require(_CAP_COORDINATE, "LinOp.to_matrix")
        # Apply the operator to every basis vector: its images are the matrix columns.
        domain_size = prod(self.domain.shape)
        codomain_size = prod(self.codomain.shape)
        if not domain_size or not codomain_size:
            return self.ops.zeros((codomain_size, domain_size), dtype=self.dtype)
        eye = self.ops.eye(domain_size, dtype=self.dtype)

        complex_storage = self.ops.is_complex_dtype(self.dtype)

        def probe(coords, unflatten, flatten, apply, out_flatten, out_unflatten):
            x = unflatten(coords)
            a = out_flatten(apply(x))
            if not complex_storage:
                return a, None

            # Probe the real and imaginary matrix units independently. A map on
            # Hermitian inputs extends complex-linearly as A(P E) - i A(P(i E)).
            ix = unflatten(1j * coords)
            b = out_flatten(apply(ix))
            unrestricted = self.ops.xp.all(flatten(ix) == 1j * flatten(x), axis=-1, keepdims=True)
            col = a
            if self.codomain._projects_coordinates:
                # For unrestricted inputs, the anti-Hermitian part of a column
                # encodes the response to i E, recovered by the output projection.
                lift = -1j * b
                col = a + (lift - out_flatten(out_unflatten(lift)))
            if self.domain._projects_coordinates:
                col = self.ops.where(unrestricted, col, a - 1j * b)

            # An unrestricted complex output cannot encode conjugation in one
            # matrix. Check both directions before returning a dense surrogate.
            prediction = out_flatten(out_unflatten(1j * col))
            scale = self.ops.max(self.ops.maximum(self.ops.abs(a), self.ops.abs(b)), axis=-1, keepdims=True)
            valid = ~unrestricted | self.ops.xp.all(
                self.ops.abs(prediction - b) <= 64 * self.ops.eps(self.dtype) * scale,
                axis=-1, keepdims=True,
            )
            return col, valid

        def checked(col, valid):
            if valid is None:
                return col
            if self.ops.is_tracing():
                return self.ops.where(valid, col, self.ops.asarray(float("nan"), dtype=self.dtype))
            if not bool(self.ops.xp.all(valid)):
                raise CapabilityError("This real-linear action has no single complex coordinate matrix.")
            return col

        try:
            rows, valid = probe(
                eye, self.domain._unflatten_batch_core, self.domain._flatten_batch_core,
                self._vapply_core, self.codomain._flatten_batch_core, self.codomain._unflatten_batch_core,
            )
        except (AttributeError, NotImplementedError, TypeError) as exc:
            warnings.warn(
                (
                    f"{type(self).__name__}.to_matrix() could not use the batched "
                    f"materialization path and is falling back to a Python loop. "
                    f"This is slower and not JIT-friendly. Original error: "
                    f"{type(exc).__name__}: {exc}"
                ),
                RuntimeWarning,
                stacklevel=2,
            )

        else:
            return self.ops.reshape(self.ops.transpose(checked(rows, valid), (1, 0)), (codomain_size, domain_size))

        columns = [
            checked(*probe(row, self.domain._unflatten_core, self.domain._flatten_core,
                           self._apply_core, self.codomain._flatten_core, self.codomain._unflatten_core))
            for row in eye
        ]
        return self.ops.stack(tuple(columns), axis=1)

    def assert_domain(self, x: Any) -> None:
        """Raise if ``x`` is not in the domain."""
        self.dom._unwrap(x, True)

    def assert_codomain(self, y: Any) -> None:
        """Raise if ``y`` is not in the codomain."""
        self.cod._unwrap(y, True)

    # tree_flatten / tree_unflatten are inherited from PyTreeNode, which owns the
    # flatten contract for every SpaceCore container and auto-registers concrete
    # subclasses with each backend's tree protocol. Every concrete LinOp is a
    # container, so the capability belongs on this base rather than being
    # re-declared (and separately registered) per operator.


LinOp._family = LinOp


def _require_linop(op: Any, name: str) -> LinOp:
    """Return ``op`` as a linear operator or raise a typed error."""
    if not isinstance(op, LinOp):
        raise TypeError(f"{name} must be a LinOp, got {type(op).__name__}.")
    return op
