from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple, cast

from ..contextual import Context
from ..functional import QuadraticForm
from ..linop import LinOp
from ..space import Element, Space
from ._utils import LinalgResult
from ._utils import _check_finite, check_tol, unwrap_input
from ._utils import normalize, require_hermitian_square
from ._utils import check_maxiter, default_initial_vector, is_converged


class _SelfAdjointAction(NamedTuple):
    """Store the callable action used by power iteration."""

    apply: Callable[[Any], Any]
    domain: Space
    ctx: Context
    rayleigh: Callable[[Any, Any], Any]
    residual_norm: Callable[[Any, Any, Any], Any]

    @property
    def ops(self) -> Any:
        """Backend operations for this action."""
        return self.ctx.ops

    @property
    def dtype(self) -> Any:
        """Default dtype for this action."""
        return self.ctx.dtype


def _action_from_linop(A: LinOp) -> _SelfAdjointAction:
    """Normalize a square linear operator into a self-adjoint action."""
    # Wrap a square LinOp as a self-adjoint action with generic diagnostics.
    A = require_hermitian_square(A, "power_iteration")
    apply = A._apply_core
    sops = A.domain
    return _SelfAdjointAction(
        apply,
        A.domain,
        A.ctx,
        sops._real_inner_core,
        lambda x, y, eigenvalue: sops._norm_core(sops._axpy_core(-eigenvalue, x, y)),
    )


def _action_from_quadratic_form(q: QuadraticForm) -> _SelfAdjointAction:
    """Normalize a quadratic form into its Hessian action."""
    sops = q.domain
    # Use the form's own Rayleigh quotient and residual when it provides them.
    hess_quad = getattr(q, "hess_quad", None)
    if callable(hess_quad):

        def rayleigh(x, y):
            return q.ops.real(cast(Any, hess_quad)(x, Hx=y))
    else:

        rayleigh = sops._real_inner_core

    hess_residual_norm = getattr(q, "hess_residual_norm", None)
    if callable(hess_residual_norm):
        residual_norm = hess_residual_norm
    else:

        def residual_norm(x, y, eigenvalue):
            return sops._norm_core(sops._axpy_core(-eigenvalue, x, y))

    return _SelfAdjointAction(q._hess_apply_core, q.domain, q.ctx, rayleigh, residual_norm)


def power_iteration(
    A: LinOp | QuadraticForm,
    *,
    x0: Element | None = None,
    tol: float = 1e-6,
    maxiter: int | None = None,
) -> LinalgResult:
    r"""
    Estimate the dominant eigenpair (largest in absolute value) of a self-adjoint action.

    The caller must ensure that the action is self-adjoint in the domain metric
    and that inputs are finite under tracing. To select the dominant eigenvalue,
    its modulus must exceed that of each other distinct eigenvalue and the start
    must have nonzero projection onto its eigenspace.

    Parameters
    ----------
    A : LinOp or QuadraticForm
        Square operator, or quadratic form implementing ``_hess_apply_core``. The
        optional diagnostics ``hess_quad(x, Hx=None)`` and
        ``hess_residual_norm(x, Hx, eigenvalue)`` receive raw payloads.
        For a spectral norm of a rectangular ``B``, pass ``B.H @ B``.
    x0 : Element or None, optional
        Nonzero element of ``A.domain``. The default is a normalized vector with generic
        coordinates ``1 + cos(0.618 k) / 2``, so it is not in the kernel of a Laplacian or
        difference operator. A zero start raises eagerly
        and returns a NaN eigenvalue with ``converged=False`` under tracing.
    tol : float, optional
        Converged when ``norm(A @ x - eigenvalue * x) < tol``.
    maxiter : int or None, optional
        Iteration cap; ``prod(A.domain.shape)`` by default.

    Returns
    -------
    LinalgResult
        ``x`` is the eigenvector estimate in ``A.domain`` and ``eigenvalue`` is its
        scalar Rayleigh quotient.

    Raises
    ------
    TypeError
        If ``A`` is neither a :class:`LinOp` nor a :class:`QuadraticForm`.
    ValueError
        If a linear operator is not square or known non-Hermitian, or an iteration
        parameter is invalid.

    See Also
    --------
    lanczos_smallest : The smallest eigenpair.

    Notes
    -----
    Convergence needs a separated dominant modulus and nonzero initial overlap with
    its eigenspace. Trefethen & Bau, *Numerical Linear Algebra*, Thm 27.1; expansion
    in a metric-orthonormal eigenbasis gives the same eigenvalue-ratio argument.
    With both ``lambda`` and ``-lambda`` present at the dominant modulus the iterate
    can oscillate. JIT-compatible on JAX with ``maxiter`` static.

    Examples
    --------
    Estimate the largest eigenvalue of a diagonal operator.

    >>> import numpy as np
    >>> import spacecore as sc
    >>> ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
    >>> X = sc.DenseCoordinateSpace((3,), ctx)
    >>> A = sc.DiagonalLinOp(ctx.asarray([1.0, 3.0, 2.0]), X, ctx)
    >>> x0 = X.element(ctx.asarray([1.0, 1.0, 1.0]))
    >>> result = sc.power_iteration(A, x0=x0, maxiter=60, tol=1e-10)
    >>> result.x.space == X
    True
    >>> np.allclose(result.eigenvalue, 3.0)
    True
    """
    # Turn either input into one self-adjoint action.
    if isinstance(A, QuadraticForm):
        action = _action_from_quadratic_form(A)
    elif isinstance(A, LinOp):
        action = _action_from_linop(A)
    else:
        raise TypeError(f"A must be a LinOp or QuadraticForm, got {type(A).__name__}.")

    maxiter = check_maxiter(maxiter, cast(Any, action))

    # Start from the deterministic generic vector unless x0 is given.
    if x0 is None:
        x = default_initial_vector(cast(Any, action))
        _check_finite(action.domain, x)
    else:
        x = unwrap_input(action.domain, x0)
    check_tol(action.ops, tol=tol)
    eigenvalue, eigenvector, converged, num_iters, residual_norm = _power_iteration_core(action, x, tol, maxiter)
    vector = action.domain._wrap(eigenvector)
    return LinalgResult(vector, converged, num_iters, residual_norm, eigenvalue=eigenvalue)


def _power_iteration_core(
    action: _SelfAdjointAction,
    x: Any,
    tol: float,
    maxiter: int,
) -> tuple[Any, Any, Any, Any, Any]:
    """Run the backend-loop implementation of power iteration."""
    sops = action.domain
    # Normalize x0 and precompute y = A x.
    x, initial_norm = normalize(sops, x)
    valid = initial_norm > 0
    if action.ops._concrete_bool(initial_norm == 0, False):
        raise ValueError("power_iteration requires a nonzero initial vector.")
    y = action.apply(x)
    # A zero iteration budget still has a well-defined starting Rayleigh pair.
    initial_value = action.rayleigh(x, y) if maxiter == 0 else action.ops.zeros_like(initial_norm)
    initial_residual = action.residual_norm(x, y, initial_value) if maxiter == 0 else float("inf")
    nan = action.ops.asarray(float("nan"), dtype=action.ops.real_dtype(action.dtype))
    initial_value = action.ops.where(valid, initial_value, nan)
    residual_norm = action.ops.where(valid, initial_residual, nan)

    # Carry: current eigenvalue estimate, normalized vector x, product y=A x,
    # residual norm, and iteration counter.
    def cond_fun(carry: tuple[Any, Any, Any, Any, int]) -> Any:
        _eigenvalue, _x, _y, res_norm, k = carry
        return (k < maxiter) & (res_norm > tol)

    def body_fun(carry: tuple[Any, Any, Any, Any, int]) -> tuple[Any, Any, Any, Any, int]:
        _eigenvalue, x, y, _residual_norm, k = carry
        # x <- A x / ||A x||; eigenvalue by the Rayleigh quotient; residual ||A x - lambda x||.
        unit_y, norm_y = normalize(sops, y)
        # If A x = 0, x itself is already a normalized zero-eigenvalue vector.
        x_next = action.ops.cond(norm_y == 0, lambda _: x, lambda _: unit_y, norm_y)
        y_next = action.apply(x_next)
        eigenvalue_next = action.rayleigh(x_next, y_next)
        k_next = k + 1

        residual_norm_next = action.residual_norm(x_next, y_next, eigenvalue_next)
        return eigenvalue_next, x_next, y_next, residual_norm_next, k_next

    eigenvalue, eigenvector, _y, residual_norm, num_iters = action.ops.while_loop(
        cond_fun,
        body_fun,
        (initial_value, x, y, residual_norm, 0),
    )
    return (
        eigenvalue,
        eigenvector,
        is_converged(residual_norm, tol),
        num_iters,
        residual_norm,
    )
