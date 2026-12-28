from __future__ import annotations

from typing import Any

import optree

from .._batching import _leading_batch_size
from ..space import Element, SpaceValidationError
from ..space.concrete._stacked import _copy
from ..linop import LinOp
from ._utils import LinalgResult, _check_finite, check_interval, check_tol, require_hermitian_square


def lobpcg(
    A: LinOp,
    X0: Element,
    *,
    largest: bool = False,
    preconditioner: LinOp | None = None,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> LinalgResult:
    r"""
    Compute the smallest or largest eigenpairs of a self-adjoint operator with LOBPCG.

    The starting block ``X0`` is one element of ``A.domain.stacked(k)``: ``k`` copies of
    a domain element along a leading axis. Each Rayleigh-Ritz step searches the span of
    the current block, its preconditioned residuals and the previous search directions.
    The solver applies ``A`` to the three blocks afresh each iteration, so the
    reported residuals hold for the returned vectors. Block arithmetic is the domain's
    own scale, axpy and inner product, mapped over the copies; elements need no
    coordinates.

    The caller must ensure that ``A`` is self-adjoint, the preconditioner is self-adjoint
    and positive definite, and the starting block has numerical rank ``k`` in that
    metric. Use a space of real dimension at least ``3*k`` and finite data and a finite,
    nonnegative tolerance when tracing. An invariant starting subspace can exclude the desired eigenvectors.

    Parameters
    ----------
    A : LinOp
        A square operator on any inner-product space.
    X0 : element of ``A.domain.stacked(k)``
        Initial block. Its leading size ``k`` is static under ``jax.jit``.
    largest : bool, optional
        Select the largest eigenvalues when true. The default selects the smallest.
    preconditioner : LinOp or None, optional
        Operator on ``A.domain``, applied to the residual block. An approximate inverse of a
        positive definite shift of ``A`` is one choice. The default uses the identity.
    max_iter : int, optional
        Maximum number of block iterations, static under ``jax.jit``.
    tol : float, optional
        Absolute tolerance for each residual norm in the domain metric.

    Returns
    -------
    LinalgResult
        ``x`` is the block of Ritz vectors, an element of ``A.domain.stacked(k)``. The matching arrays ``eigenvalue`` and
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

    Coefficients follow ``A.domain.scalar_field``: complex on a complex coordinate space,
    so each complex eigenline fills one slot, and real on Hermitian matrix spaces.

    Examples
    --------
    >>> import numpy as np
    >>> import spacecore as sc
    >>> ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
    >>> X = sc.DenseCoordinateSpace((6,), ctx)
    >>> A = sc.DiagonalLinOp(ctx.asarray([5.0, 1.0, 4.0, 2.0, 6.0, 3.0]), X, ctx)
    >>> rng = np.random.default_rng(0)
    >>> X0 = X.stacked(2).element(ctx.asarray(rng.standard_normal((2, 6))))
    >>> result = sc.lobpcg(A, X0, tol=1e-10)
    >>> np.allclose(result.eigenvalue, [1.0, 2.0])
    True
    """
    A = require_hermitian_square(A, "lobpcg")
    max_iter = check_interval(max_iter, "max_iter")
    check_tol(A.ops, tol=tol)
    ops, dom = A.ops, A.domain
    checked = dom._checks_at_least("cheap")
    if checked and not hasattr(X0, "space"):
        raise SpaceValidationError("lobpcg requires an element of A.domain.stacked(k).")
    # Reuse the block owner so tracing never needs to construct a stack.
    stack = X0.space
    X0 = stack._unwrap(X0)
    k = _leading_batch_size(stack, X0, require_axis=True)
    if k < 1:
        raise ValueError("lobpcg needs at least one starting element.")
    if checked:
        expected = dom.stacked(k)
        if stack != expected:
            raise SpaceValidationError(f"lobpcg requires an element of {expected!r}, got {stack!r}.")
        _check_finite(expected, X0)
    if preconditioner is not None:
        if not isinstance(preconditioner, LinOp):
            raise TypeError(f"lobpcg: preconditioner must be a LinOp, got {type(preconditioner).__name__}.")
        if preconditioner.domain != dom or preconditioner.codomain != dom:
            raise ValueError("lobpcg: the preconditioner must map A.domain to itself.")

    # Block algebra is the domain's own, mapped over the leading copy axis: no coordinates.
    vmap = ops.vmap
    apply = A._vapply_core
    precond = None if preconditioner is None else preconditioner._vapply_core

    def concat(*blocks: Any) -> Any:
        return optree.tree_map(lambda *leaves: ops.concatenate(leaves, axis=0), *blocks, namespace="spacecore")

    def rows(V: Any, start: int) -> Any:
        return optree.tree_map(lambda leaf: leaf[start:], V, namespace="spacecore")

    complex_field = dom.scalar_field == "complex"
    real = ops.real_dtype(A.ctx.dtype)
    sign = -1.0 if largest else 1.0  # largest eigenpairs of A are the smallest of -A
    cutoff = ops.eps(real) ** (2 / 3)  # Gram eigenvalues below this (relative) are rank loss

    inner = dom._inner_core if complex_field else dom._real_inner_core

    def gram(U: Any, V: Any) -> Any:
        """Matrix of inner products <U_i, V_j>, real on a real vector space such as Hermitian matrices."""
        return vmap(lambda u: vmap(lambda v: inner(u, v))(V))(U)

    def rayleigh_ritz(S: Any, AS: Any) -> tuple[Any, Any, Any]:
        """Return coefficients, values and rank of the k extreme Ritz pairs on span(S).

        Coefficients are len(S) x k; if span(S) lost directions, some returned vectors are zero.
        """
        G, H = gram(S, S), gram(S, AS)
        H = sign * (H + ops.conj(ops.transpose(H))) / 2
        # Scale to unit diagonal, then whiten; drop directions the Gram matrix cannot see.
        g = ops.real(ops.diagonal(G))
        d = ops.where(g > 0, 1 / ops.sqrt(ops.where(g > 0, g, ops.ones_like(g))), ops.zeros_like(g))
        w, Q = ops.eigh(d[:, None] * G * d[None, :])
        keep = w > cutoff * ops.max(w)
        T = Q * ops.where(keep, 1 / ops.sqrt(ops.where(keep, w, ops.ones_like(w))), ops.zeros_like(w))
        Hw = ops.conj(ops.transpose(T)) @ (d[:, None] * H * d[None, :]) @ T
        big = 2 * ops.max(ops.sum(ops.abs(Hw), axis=1)) + 1  # beyond every kept eigenvalue
        penalty = ops.where(keep, ops.zeros_like(w), big * ops.ones_like(w))
        theta, Y = ops.eigh(Hw + ops.astype(ops.diag(penalty), Hw.dtype))
        full = ops.sum(ops.where(keep, ops.ones_like(w), ops.zeros_like(w))) >= k
        C = d[:, None] * (T @ Y[:, :k])
        return C, sign * theta[:k], full

    def combine(C: Any, S: Any) -> Any:
        """Element j is sum_a C[a, j] S_a, by the domain's scale and axpy."""
        def column(c: Any) -> Any:
            acc = dom._scale_core(c[0], _copy(S, 0))
            for a in range(1, C.shape[0]):
                acc = dom._axpy_core(c[a], _copy(S, a), acc)
            return acc
        return vmap(column)(ops.transpose(C))

    def residuals(X: Any, AX: Any, theta: Any) -> Any:
        return vmap(lambda t, x, ax: dom._axpy_core(-t, x, ax))(theta, X, AX)

    def residual_norms(R: Any) -> Any:
        return vmap(dom._norm_core)(R)

    # Start from the Ritz pairs of span(X0); P = 0 until the first update.
    C, theta, full = rayleigh_ritz(X0, apply(X0))
    X = combine(C, X0)
    AX = apply(X)
    tol_s = ops.asarray(tol, dtype=real)

    def cond_fun(state: tuple) -> Any:
        i, _X, _AX, _P, _theta, rnorm, _full = state
        return (i < max_iter) & (ops.max(rnorm) > tol_s)

    def body_fun(state: tuple) -> tuple:
        i, X, AX, P, theta, _rnorm, _full = state
        R = residuals(X, AX, theta)
        W = R if precond is None else precond(R)
        S = concat(X, W, P)
        # Fresh images of the whole trial block: images updated by linear combination drift once
        # whitening amplifies coefficients (lobpcg-search-direction-drift).
        C, theta, full = rayleigh_ritz(S, apply(S))
        X_new = combine(C, S)
        AX_new = apply(X_new)  # fresh, so the residuals certify the returned vectors
        P = combine(C[k:], rows(S, k))  # the new step, without the old X
        return i + 1, X_new, AX_new, P, theta, residual_norms(residuals(X_new, AX_new, theta)), full

    i, X, _AX, _P, theta, rnorm, full = ops.while_loop(
        cond_fun, body_fun, (0, X, AX, optree.tree_map(ops.zeros_like, X, namespace="spacecore"), theta, residual_norms(residuals(X, AX, theta)), full)
    )
    # A zero Ritz vector has a zero residual; only a block that kept k directions certifies.
    return LinalgResult(stack._wrap(X), (ops.max(rnorm) <= tol_s) & full, i, rnorm, eigenvalue=theta)
