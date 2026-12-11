from __future__ import annotations

from typing import Any, Sequence

from ..linop import LinOp
from ._utils import LinalgResult, check_input, check_interval, check_tol, require_hermitian_square


def lobpcg(
    A: LinOp,
    X0: Sequence[Any],
    *,
    largest: bool = False,
    preconditioner: LinOp | None = None,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> LinalgResult:
    r"""
    Compute the smallest or largest eigenpairs of a self-adjoint operator with LOBPCG.

    The block size ``k`` is the length of ``X0``. Each Rayleigh-Ritz step searches the
    span of the current block, its preconditioned residuals and the previous search
    directions. The solver applies ``A`` afresh to all three blocks each iteration
    (``3*k`` applications), so the reported residuals hold for the returned vectors.
    Vector arithmetic uses the inner product of ``A.domain``.

    The caller must ensure that ``A`` is self-adjoint, the preconditioner is self-adjoint
    and positive definite, and the starting block has numerical rank ``k`` in that
    metric. Use a space of real dimension at least ``3*k`` and finite data and a finite,
    nonnegative tolerance when tracing. An invariant starting subspace can exclude the desired eigenvectors.

    Parameters
    ----------
    A : LinOp
        A square operator on an inner-product space.
    X0 : sequence of elements
        Initial block of elements of ``A.domain``. Its length is static under ``jax.jit``.
    largest : bool, optional
        Select the largest eigenvalues when true. The default selects the smallest.
    preconditioner : LinOp or None, optional
        Operator on ``A.domain`` applied to each residual. An approximate inverse of a
        positive definite shift of ``A`` is one choice. The default uses the identity.
    max_iter : int, optional
        Maximum number of block iterations, static under ``jax.jit``.
    tol : float, optional
        Absolute tolerance for each residual norm in the domain metric.

    Returns
    -------
    LinalgResult
        ``x`` contains the Ritz vectors. The matching arrays ``eigenvalue`` and
        ``residual_norm`` follow ascending order of eigenvalue, or descending order
        when ``largest=True``. ``num_iters`` counts completed block iterations.
        ``converged`` requires a full block and every reported residual within ``tol``.
        Rank loss can leave a zero vector in an unsuccessful result.

    Raises
    ------
    TypeError
        If an operator has the wrong type or a parameter has an invalid type.
    ValueError
        If ``A`` fails the square or self-adjointness check, the preconditioner acts on
        another space, the starting block is empty, or a parameter is out of range.

    Notes
    -----
    Knyazev, `Toward the Optimal Preconditioned Eigensolver
    <https://doi.org/10.1137/S1064827500366124>`_, *SIAM J. Sci. Comput.*
    23 (2001), Algorithm 5.1, p. 527, gives the three-block recurrence.
    The implementation whitens the scaled trial Gram matrix and moves discarded
    directions above the retained spectrum using a Gershgorin bound. This keeps
    the projected problem at a fixed size inside the compiled loop.

    Orthogonality uses the real part of the inner product. For a complex-linear
    Hermitian operator, ``x`` and ``1j*x`` can occupy separate slots for the same
    complex eigenline. Hermitian matrix spaces use real scalars.

    Examples
    --------
    >>> import numpy as np
    >>> import spacecore as sc
    >>> ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
    >>> X = sc.DenseCoordinateSpace((6,), ctx)
    >>> A = sc.DiagonalLinOp(ctx.asarray([5.0, 1.0, 4.0, 2.0, 6.0, 3.0]), X, ctx)
    >>> rng = np.random.default_rng(0)
    >>> result = sc.lobpcg(A, [ctx.asarray(rng.standard_normal(6)) for _ in range(2)], tol=1e-10)
    >>> np.allclose(result.eigenvalue, [1.0, 2.0])
    True
    """
    A = require_hermitian_square(A, "lobpcg")
    max_iter = check_interval(max_iter, "max_iter")
    check_tol(A.ops, tol=tol)
    X0 = tuple(X0)
    if not X0:
        raise ValueError("lobpcg needs at least one starting element.")
    for x in X0:
        check_input(A.domain, x)
    if preconditioner is not None:
        if not isinstance(preconditioner, LinOp):
            raise TypeError(f"lobpcg: preconditioner must be a LinOp, got {type(preconditioner).__name__}.")
        if preconditioner.domain != A.domain or preconditioner.codomain != A.domain:
            raise ValueError("lobpcg: the preconditioner must map A.domain to itself.")

    ops, dom, apply, k = A.ops, A.domain, A._apply_core, len(X0)
    precond = (lambda r: r) if preconditioner is None else preconditioner._apply_core
    real = ops.real_dtype(A.ctx.dtype)
    sign = -1.0 if largest else 1.0  # largest eigenpairs of A are the smallest of -A
    cutoff = ops.eps(real) ** (2 / 3)  # Gram eigenvalues below this (relative) are rank loss

    def gram(U: tuple, V: tuple) -> Any:
        return ops.stack([ops.stack([dom._real_inner_core(u, v) for v in V]) for u in U])

    def lincomb(V: tuple, C: Any) -> tuple:
        # Column j of C holds the coefficients of output j.
        out = []
        for j in range(C.shape[1]):
            acc = dom._scale_core(C[0, j], V[0])
            for a in range(1, len(V)):
                acc = dom._axpy_core(C[a, j], V[a], acc)
            out.append(acc)
        return tuple(out)

    def rayleigh_ritz(S: tuple, AS: tuple) -> tuple[Any, Any, Any]:
        """Coefficients (len(S) x k), values of the k extreme Ritz pairs on span(S), and whether
        span(S) kept k directions; if not, some returned vectors are zero."""
        G, H = gram(S, S), gram(S, AS)
        H = sign * (H + ops.transpose(H)) / 2
        # Scale to unit diagonal, then whiten; drop directions the Gram matrix cannot see.
        g = ops.diagonal(G)
        d = ops.where(g > 0, 1 / ops.sqrt(ops.where(g > 0, g, ops.ones_like(g))), ops.zeros_like(g))
        w, Q = ops.eigh(d[:, None] * G * d[None, :])
        keep = w > cutoff * ops.max(w)
        T = Q * ops.where(keep, 1 / ops.sqrt(ops.where(keep, w, ops.ones_like(w))), ops.zeros_like(w))
        Hw = ops.transpose(T) @ (d[:, None] * H * d[None, :]) @ T
        big = 2 * ops.max(ops.sum(ops.abs(Hw), axis=1)) + 1  # beyond every kept eigenvalue
        theta, Y = ops.eigh(Hw + ops.diag(ops.where(keep, ops.zeros_like(w), big * ops.ones_like(w))))
        full = ops.sum(ops.where(keep, ops.ones_like(w), ops.zeros_like(w))) >= k
        return d[:, None] * (T @ Y[:, :k]), sign * theta[:k], full

    def residual_norms(X: tuple, AX: tuple, theta: Any) -> Any:
        return ops.stack([dom._norm_core(dom._axpy_core(-theta[j], X[j], AX[j])) for j in range(k)])

    # Start from the Ritz pairs of span(X0); P = 0 until the first update.
    AX0 = tuple(apply(x) for x in X0)
    C, theta, full = rayleigh_ritz(X0, AX0)
    X = lincomb(X0, C)
    AX = tuple(apply(x) for x in X)
    zero = tuple(dom._scale_core(0.0, x) for x in X)
    tol_s = ops.asarray(tol, dtype=real)

    def cond_fun(state: tuple) -> Any:
        i, _X, _AX, _P, _theta, rnorm, _full = state
        return (i < max_iter) & (ops.max(rnorm) > tol_s)

    def body_fun(state: tuple) -> tuple:
        i, X, AX, P, theta, _rnorm, _full = state
        W = tuple(precond(dom._axpy_core(-theta[j], X[j], AX[j])) for j in range(k))
        # Fresh images of W and P: images updated by linear combination drift once whitening
        # amplifies coefficients, and diverge on clustered spectra (lobpcg-search-direction-drift).
        AW, AP = tuple(apply(w) for w in W), tuple(apply(p) for p in P)
        C, theta, full = rayleigh_ritz(X + W + P, AX + AW + AP)
        X_new = lincomb(X + W + P, C)
        AX_new = tuple(apply(x) for x in X_new)  # fresh, so the residuals certify the returned vectors
        P = lincomb(W + P, C[k:])  # the new step, without the old X
        return i + 1, X_new, AX_new, P, theta, residual_norms(X_new, AX_new, theta), full

    i, X, _AX, _P, theta, rnorm, full = ops.while_loop(
        cond_fun, body_fun, (0, X, AX, zero, theta, residual_norms(X, AX, theta), full)
    )
    # A zero Ritz vector has a zero residual; only a block that kept k directions certifies.
    return LinalgResult(X, (ops.max(rnorm) <= tol_s) & full, i, rnorm, eigenvalue=theta)
