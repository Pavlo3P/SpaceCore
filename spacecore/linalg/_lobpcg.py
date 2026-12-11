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
    Approximate the k smallest (or largest) eigenpairs of a Hermitian operator by LOBPCG.

    Each iteration applies ``A`` to 2k elements and solves a Rayleigh-Ritz problem on the
    span of the current block ``X``, the preconditioned residuals ``W = T(A X - X Theta)``
    and the previous search directions ``P``. All vector work uses the space algebra of
    ``A.domain`` and its real inner product, so any space works, as in
    :func:`lanczos_smallest`.

    The caller must ensure that ``A`` (and any preconditioner) is self-adjoint and the
    preconditioner positive definite in the domain metric, that the k elements of ``X0``
    are linearly independent, and that 3k does not exceed the dimension of the space. On a
    complex space the inner product is the real part of the Hermitian one, so every
    eigenvalue appears twice (for ``x`` and ``i x``); ask for twice as many pairs.

    Parameters
    ----------
    A : LinOp
        Square operator, Hermitian in the domain's inner product.
    X0 : sequence of elements
        k starting elements of ``A.domain``; k is static under ``jax.jit``.
    largest : bool, optional
        Return the largest eigenpairs instead of the smallest.
    preconditioner : LinOp or None, optional
        ``T``, applied to the residuals; an approximate inverse of ``A`` (shifted to be
        positive definite) speeds convergence.
    max_iter : int, optional
        Maximum number of iterations; static under ``jax.jit``.
    tol : float, optional
        Stop when every residual norm ``||A x_j - theta_j x_j||`` is at most ``tol``.

    Returns
    -------
    LinalgResult
        ``x`` is a tuple of k orthonormal Ritz vectors, ``eigenvalue`` the k Ritz values in
        ascending order (descending when ``largest``), ``residual_norm`` their k residual
        norms, ``num_iters`` the iterations run.

    Raises
    ------
    TypeError
        If ``A`` or ``preconditioner`` is not a :class:`LinOp`.
    ValueError
        If ``A`` is not square or is known non-Hermitian, ``X0`` is empty, or a
        parameter is invalid.

    Notes
    -----
    Rank-deficient directions in the Rayleigh-Ritz basis (for example the zero ``P`` of
    the first iteration) are removed by whitening its Gram matrix, and get an eigenvalue
    beyond the Gershgorin bound so they are never selected. The subspace therefore keeps
    its size 3k, and the loop compiles to one graph.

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
    X, AX = lincomb(X0, C), lincomb(AX0, C)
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
        X_new, AX_new = lincomb(X + W + P, C), lincomb(AX + AW + AP, C)
        P = lincomb(W + P, C[k:])  # the new step, without the old X
        return i + 1, X_new, AX_new, P, theta, residual_norms(X_new, AX_new, theta), full

    i, X, _AX, _P, theta, rnorm, full = ops.while_loop(
        cond_fun, body_fun, (0, X, AX, zero, theta, residual_norms(X, AX, theta), full)
    )
    # A zero Ritz vector has a zero residual; only a block that kept k directions certifies.
    return LinalgResult(X, (ops.max(rnorm) <= tol_s) & full, i, rnorm, eigenvalue=theta)
