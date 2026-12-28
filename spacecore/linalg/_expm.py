from __future__ import annotations

from ..linop import LinOp
from ..space import Element
from ._lanczos import _KrylovBasis, _lanczos_basis_and_tridiag
from ._utils import check_interval, require_hermitian_square
from ._utils import check_tol, unwrap_input
from ._utils import LinalgResult


def expm_multiply(
    A: LinOp,
    v: Element,
    t: float | complex = 1.0,
    *,
    max_iter: int = 30,
    tol: float = 1e-10,
) -> LinalgResult:
    r"""
    Compute :math:`\exp(t A) v` by Lanczos projection, without forming ``A``.

    The caller must ensure that ``A`` is self-adjoint in the domain metric, that
    inputs are finite under tracing, and that the scalar field admits scaling by ``t``.

    Parameters
    ----------
    A : LinOp
        Square operator, Hermitian in the domain's inner product. Known non-Hermitian
        operators are rejected; unknown ones are trusted.
    v : Element
        Input in ``A.domain``. Zero returns zero without applying ``A``.
    t : float or complex, optional
        Scalar multiplying ``A``. Non-real time requires a complex scalar field.
    max_iter : int, optional
        Maximum Krylov dimension. Static under ``jax.jit``.
    tol : float, optional
        Breakdown threshold for the Lanczos coefficients of ``t A``, and the indicator
        value below which ``converged`` is set.

    Returns
    -------
    LinalgResult
        ``x`` belongs to ``A.domain``, ``num_iters`` is the Krylov dimension reached, and
        ``residual_norm`` the normalized projection indicator
        :math:`|t| \beta_m |\phi_{m-1}|` of :math:`t A`, unchanged when ``A`` is scaled
        by ``c`` and ``t`` by ``1/c``. It estimates the local projection residual and is
        not a bound on the error of ``x``. The approximation is
        ``norm(v) V_m exp(t T_m) e_1`` in a metric-orthonormal basis.
        Higham, *Functions of Matrices*, Sec. 13.2.2, Eq. (13.7) for the approximation;
        the indicator is Saad's estimate in the same section, p. 306.

    Raises
    ------
    TypeError
        If ``A`` is not a :class:`LinOp`.
    ValueError
        If ``A`` is not square, is known non-Hermitian, or ``max_iter`` is invalid.

    See Also
    --------
    lanczos_smallest : The same Krylov projection, for eigenpairs.

    Examples
    --------
    Apply the exponential of a diagonal operator.

    >>> import numpy as np
    >>> import spacecore as sc
    >>> ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
    >>> X = sc.DenseCoordinateSpace((2,), ctx)
    >>> A = sc.DiagonalLinOp(ctx.asarray([0.0, 1.0]), X, ctx)
    >>> v = X.element(ctx.asarray([2.0, 3.0]))
    >>> result = sc.expm_multiply(A, v, t=0.5, max_iter=5)
    >>> np.allclose(result.x.array, [2.0, 3.0 * np.exp(0.5)], atol=1e-10)
    True
    """
    # Validate once: square, not provably non-Hermitian, valid parameters.
    A = require_hermitian_square(A, "expm_multiply")
    max_iter = check_interval(max_iter, "max_iter")
    dom = A.domain
    v = unwrap_input(dom, v)
    dom.check_scalar(t)
    check_tol(A.ops, tol=tol)

    ops = A.ops
    ctx = A.ctx
    real_dtype = ops.real_dtype(ctx.dtype)
    # Breakdown and the residual indicator measure t A, the operator actually
    # exponentiated: testing beta <= tol / |t| on A's coefficients equals testing |t| beta
    # <= tol, so rescaling A by c and t by 1/c changes neither, at no per-step cost.
    scale = ops.asarray(abs(t), dtype=real_dtype)  # builtin abs: t may be complex in a real context
    tol_A = ops.where(scale > 0, tol / ops.where(scale > 0, scale, ops.ones_like(scale)),
                      ops.asarray(float("inf"), dtype=real_dtype))
    # Lanczos basis V and tridiagonal T = V* A V.
    basis = _lanczos_basis_and_tridiag(A, v, max_iter, tol_A, real_dtype, check_every=1)

    # Zero the inactive block of T, so the fixed-size eigh sees only the m-dimensional part.
    m = basis.krylov_dim
    idx = ops.arange(max_iter)
    active_mask = idx < m
    active_matrix_mask = active_mask[:, None] & active_mask[None, :]
    T_safe = ops.where(active_matrix_mask, basis.T, ops.zeros_like(basis.T))

    # exp(t T) e1 from the eigendecomposition of the small T.
    eigvals, eigvecs = ops.eigh(T_safe)
    exp_eigs = ops.exp(t * eigvals)
    spectral_coeffs = exp_eigs * eigvecs[0, :]
    expT_e1 = ops.asarray(eigvecs, dtype=spectral_coeffs.dtype) @ spectral_coeffs
    expT_e1 = ops.where(active_mask, expT_e1, ops.zeros_like(expT_e1))

    # exp(t A) v is approximately ||v|| V exp(t T) e1.
    vectors = _KrylovBasis(dom, v, max_iter + 1)
    result = dom._scale_core(basis.initial_norm, vectors.lincomb(basis.V, expT_e1, m))
    if dom._checks_at_least("cheap"):
        dom._check_member(result)

    # Residual estimate |t| beta_m |phi_{m-1}|.
    last_coeff = ops.abs(ops.take(expT_e1, m - 1, axis=0))
    residual_estimate = scale * ops.take(basis.betas, m, axis=0) * last_coeff
    converged = residual_estimate <= tol

    return LinalgResult(dom._wrap(result), converged, m, residual_estimate)
