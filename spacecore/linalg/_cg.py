from __future__ import annotations

from typing import Any

from ..linop import LinOp
from ..space import Element
from ._utils import DEFAULT_CONVERGENCE_CHECK_INTERVAL, check_interval, check_maxiter
from ._utils import check_tol, unwrap_input
from ._utils import LinalgResult
from ._utils import require_hermitian_square
from ._utils import is_converged
from ._utils import (
    coordinate_max,
    require_strict_cg_preconditions,
    should_check_iteration,
    threshold,
)


def cg(
    A: LinOp,
    b: Element,
    *,
    x0: Element | None = None,
    tol: float = 1e-6,
    atol: float = 0.0,
    maxiter: int | None = None,
    check_every: int = DEFAULT_CONVERGENCE_CHECK_INTERVAL,
    preconditioner: LinOp | None = None,
) -> LinalgResult:
    r"""
    Solve :math:`A x = b` by conjugate gradients.

    ``A`` must be square (``A.domain == A.codomain``), Hermitian and positive-definite
    in the domain's inner product. The iteration uses forward actions of ``A``
    and the optional preconditioner.

    The caller must ensure that ``A`` and any preconditioner are self-adjoint and
    positive definite in the domain metric, and that inputs are finite under tracing.
    A successful strict curvature probe checks only its chosen direction.

    Parameters
    ----------
    A : LinOp
        Hermitian positive-definite operator. Standard checks reject an operator
        known to be non-Hermitian. Strict checks also probe one direction.
    b : Element
        Right-hand side owned by ``A.codomain``.
    x0 : Element or None, optional
        Initial guess in ``A.domain``, zero by default.
    tol : float, optional
        Converged when the residual norm is below ``atol + tol * norm(b)``.
    atol : float, optional
        Absolute residual tolerance.
    maxiter : int or None, optional
        Iteration cap; ``prod(A.domain.shape)`` by default.
    check_every : int, optional
        Test convergence every this many iterations, and on the last one.
    preconditioner : LinOp or None, optional
        Operator ``K`` on ``A.domain`` approximating the inverse of ``A``, self-adjoint
        and positive definite in ``A.domain``; each residual ``r`` is preconditioned to
        ``K r``. The residual is still measured in ``A.domain``'s norm.

    Returns
    -------
    LinalgResult
        ``x`` belongs to ``A.domain``. The convergence flag, iteration count and
        residual norm remain scalars.

    Raises
    ------
    TypeError
        If ``A`` is not a :class:`LinOp`.
    ValueError
        If ``A`` is not square or an iteration parameter is invalid.

    See Also
    --------
    lsqr : Least squares for rectangular operators.

    Notes
    -----
    JIT-compatible on JAX with ``maxiter`` and ``check_every`` static. Stops early when
    the preconditioned residual inner product or curvature becomes non-positive. Trefethen & Bau, *Numerical Linear Algebra*, Algorithm 38.1.
    In an orthonormal basis the metric recurrence is ordinary CG; complex spaces
    use conjugate inner products, and a nonzero ``x0`` starts from ``b - A x0``.

    Examples
    --------
    Solve a small positive-definite system.

    >>> import numpy as np
    >>> import spacecore as sc
    >>> ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
    >>> X = sc.DenseCoordinateSpace((3,), ctx)
    >>> M = ctx.asarray([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])
    >>> A = sc.DenseLinOp(M, X, X, ctx)
    >>> b = X.element(ctx.asarray([1.0, 2.0, 3.0]))
    >>> result = sc.cg(A, b, tol=1e-10)
    >>> bool(result.converged)
    True
    >>> np.allclose(M @ result.x.value, b.value)
    True
    """
    # Validate once, up front: square, not provably non-Hermitian, valid b and parameters.
    A = require_hermitian_square(
        A,
        "cg",
        "cg requires A to be Hermitian/self-adjoint with respect to "
        "A.domain.inner, but A was determined to be provably "
        "non-self-adjoint in this geometry. For example, a symmetric "
        "matrix wrapped as a DenseLinOp on a weighted (non-Euclidean) "
        "inner-product space is not self-adjoint under the weighted inner "
        "product. Build a valid operator instead, e.g. a normal operator "
        "A.H @ A + lam * Identity (which is self-adjoint in any geometry), "
        "or use a Euclidean space where the symmetric matrix is "
        "self-adjoint."
    )
    require_strict_cg_preconditions(A)
    b = unwrap_input(A.codomain, b)
    check_tol(A.ops, tol=tol, atol=atol)
    maxiter = check_maxiter(maxiter, A)
    check_every = check_interval(check_every)

    # Resolve check-free cores once; the hot loop then skips per-iteration
    # validation while honoring any custom geometry the spaces define.
    apply = A._apply_core
    dom = A.domain
    cod = A.codomain

    # Preconditioning z = K r; without K, z = r and this is plain CG.
    if preconditioner is None:
        def precond(r: Any) -> Any:
            return r
    else:
        if not isinstance(preconditioner, LinOp):
            raise TypeError(f"cg: preconditioner must be a LinOp, got {type(preconditioner).__name__}.")
        if preconditioner.domain != A.domain or preconditioner.codomain != A.domain:
            raise ValueError("cg: the preconditioner must map A.domain to itself.")
        precond = preconditioner._apply_core

    # Initial residual r = b - A x; the first search direction is z = K r.
    zero = dom._zeros_core()
    x = zero if x0 is None else unwrap_input(dom, x0)
    r = cod._add_core(b, cod._scale_core(-1.0, apply(x)))
    # Solve A d = r0 / s for a correction, x = x0 + s d, with s the largest coordinate of r0
    # (at least the smallest normal number): squared norms of representable residuals neither
    # underflow nor overflow, 1 / s is finite, and x0 is never divided. ||b|| is rescaled the
    # same way by its own largest coordinate. Cost: two reductions and three scalings per solve.
    real_dtype = A.ops.real_dtype(A.dtype)
    x_start, s = x, 1.0
    r_max, b_max = coordinate_max(cod, r), coordinate_max(cod, b)
    if r_max is not None and b_max is not None:
        tiny = A.ops.asarray(A.ops.xp.finfo(A.ops.sanitize_dtype(real_dtype)).tiny, dtype=real_dtype)
        s = A.ops.maximum(A.ops.asarray(r_max, dtype=real_dtype), tiny)
        s_b = A.ops.maximum(A.ops.asarray(b_max, dtype=real_dtype), tiny)
        # tol ||b|| in units of s. tol multiplies s_b before the division: s_b / s alone can
        # overflow, and tol = 0 would then give 0 * inf = NaN; s_b * ||b / s_b|| keeps ||b|| finite.
        tol_norm_b = (max(float(tol), 0.0) * s_b / s) * cod._norm_core(cod._scale_core(1.0 / s_b, b))
        r = cod._scale_core(1.0 / s, r)
    else:
        tol_norm_b = threshold(cod._norm_core(b), tol, 0.0)
    x = zero
    p = precond(r)
    rs = dom._real_inner_core(r, p)
    residual_norm = dom._norm_core(r)
    # Stop when ||r|| <= atol + tol ||b||, measured in units of s (tol_norm_b already is).
    threshold_value = tol_norm_b + max(float(atol), 0.0) / s
    # Scalar diagnostics are real even for a complex operator (ADR-015).

    def cond_fun(carry: tuple[Any, Any, Any, Any, Any, int, Any]) -> Any:
        _x, _r, _p, _rs, res_norm, k, active = carry
        # Continue while under the cap, not converged, and still making progress.
        return (k < maxiter) & (res_norm > threshold_value) & active

    def body_fun(
        carry: tuple[Any, Any, Any, Any, Any, int, Any],
    ) -> tuple[Any, Any, Any, Any, Any, int, Any]:
        x, r, p, rs, _residual_norm, k, _active = carry
        # Step length alpha = <r, z> / <p, A p>; freeze once curvature or residual vanishes.
        Ap = apply(p)
        pAp = dom._real_inner_core(p, Ap)
        active = (rs > 0) & (pAp > 0)
        # Divide directly: reciprocals of small positive curvatures can overflow
        # even when the CG step is exactly one.
        safe_pAp = A.ops.where(active, pAp, A.ops.ones_like(pAp))
        alpha = A.ops.where(active, rs / safe_pAp, A.ops.zeros_like(rs))
        # Move x along p and update the residual without another apply.
        x_next = dom._axpy_core(alpha, p, x)
        r_next = cod._axpy_core(-alpha, Ap, r)
        z_next = precond(r_next)
        rs_next = dom._real_inner_core(r_next, z_next)
        # New direction p = z + beta p, with beta = <r_new, z_new> / <r, z>.
        safe_rs = A.ops.where(active, rs, A.ops.ones_like(rs))
        beta = A.ops.where(active, rs_next / safe_rs, A.ops.zeros_like(rs_next))
        p_next = dom._axpy_core(beta, p, z_next)
        k_next = k + 1
        # Refresh the reported residual norm only on check iterations.
        should_refresh_residual = should_check_iteration(k_next, maxiter, check_every) | (~active)
        residual_norm_next = A.ops.cond(
            should_refresh_residual,
            (lambda _: A.ops.sqrt(rs_next)) if preconditioner is None else (lambda _: dom._norm_core(r_next)),
            lambda _: _residual_norm,
            A.ops.asarray(0.0, dtype=real_dtype),
        )
        return x_next, r_next, p_next, rs_next, residual_norm_next, k_next, active

    # One backend while-loop, so the whole solve can be jitted.
    x, _r, _p, _rs, residual_norm, num_iters, _active = A.ops.while_loop(
        cond_fun,
        body_fun,
        (x, r, p, rs, residual_norm, 0, A.ops.asarray(True)),
    )
    converged = is_converged(residual_norm, threshold_value)
    solution = dom._wrap(dom._axpy_core(s, x, x_start))
    return LinalgResult(solution, converged, num_iters, s * residual_norm)
