from __future__ import annotations

from typing import Any, Callable, Tuple

from ..checks import HermitianCheck, SpaceValidationError, SquareMatrixCheck
from ..base import EuclideanJordanAlgebraSpace, StarSpace
from ._dense_coordinate import DenseCoordinateSpace
from ..._checks import CheckLevel
from ..._checks import checked_method
from ...types import DenseArray
from ...contextual import Context


class HermitianSpace(DenseCoordinateSpace, StarSpace, EuclideanJordanAlgebraSpace):
    r"""
    Dense ``n x n`` Hermitian matrices with the Frobenius inner product.

    A real vector space: scaling by a non-real number is rejected. Membership checks
    Hermitian structure up to ``atol``/``rtol``.
    Horn & Johnson, *Matrix Analysis*, 2nd ed., Thm 4.1.5 (spectral decomposition).

    Parameters
    ----------
    n : int
        Matrix dimension.
    atol, rtol : float, optional
        Tolerances of the Hermitian check. When omitted, both are ``sqrt(eps)`` of the
        real dtype, so computed Hermitian matrices (``K R K^H``) pass despite rounding.
    enforce_herm : bool, optional
        Whether membership checks Hermitian structure at all.
    ctx : Context, str, or None, optional
        Backend context.
    check_level : {"none", "cheap", "standard", "strict"}, optional
        Validation level; the ambient default when omitted.
    """

    # Hermitian matrices with complex entries form a *real* vector space of
    # dimension n^2 -- their complex span is all of Mat(n, C). The dtype says
    # "complex" (correctly, about the entries); the scalars are real either way.
    _fields = ("n", "atol", "rtol", "enforce_herm", "ctx")

    declared_scalar_field = "real"
    _projects_coordinates = True

    def __init__(
        self,
        n: int,
        atol: float | None = None,
        rtol: float | None = None,
        enforce_herm: bool = True,
        ctx: Context | str | None = None,
        check_level: CheckLevel | None = None,
    ):
        # An n x n coordinate space plus Hermitian-check tolerances.
        if n <= 0:
            raise ValueError("n must be positive.")

        shape = (n, n)
        super(HermitianSpace, self).__init__(shape, ctx, check_level=check_level)

        self.atol = atol
        self.rtol = rtol
        self.enforce_herm = enforce_herm

    # Equality is inherited from DenseCoordinateSpace (backend gate + field +
    # shape (= n) + fixed Frobenius geometry). The membership tolerances
    # ``atol``/``rtol``/``enforce_herm`` are deliberately NOT part of identity:
    # they are validation policy (like ``check_level``), not the mathematical
    # space of n x n Hermitian matrices they describe.

    def _space_descriptor(self) -> str:
        """Return ``Herm(n)``; the real/complex field shows in the dtype tag."""
        return f"Herm({self.n})"

    @property
    def n(self) -> int:
        """Matrix dimension of this Hermitian space."""
        return self.shape[0]

    def _local_checks(self):
        """Return membership checks local to Hermitian spaces."""
        # Membership: square, and Hermitian within the tolerances. The default is sqrt(eps):
        # exact zero rejected every computed Hermitian product over its rounding error.
        ops = self.ops
        default = float(ops.xp.finfo(ops.sanitize_dtype(ops.real_dtype(self.dtype))).eps) ** 0.5
        return (
            SquareMatrixCheck(),
            HermitianCheck(
                atol=default if self.atol is None else self.atol,
                rtol=default if self.rtol is None else self.rtol,
                enforce=self.enforce_herm,
            ),
        )

    def is_hermitian(self, x: DenseArray) -> bool:
        """Return whether ``x`` satisfies this space's Hermitian check."""
        return self._local_checks()[1].is_valid(self, x)

    def symmetrize(self, x: DenseArray) -> DenseArray:
        r"""Project ``x`` onto the Hermitian subspace as :math:`(X + X^*) / 2`."""
        x_adj = self.ops.conj(self.ops.swapaxes(x, -1, -2))
        return (x + x_adj) * 0.5

    def _star_core(self, x: DenseArray) -> DenseArray:
        """Return the canonical star operation for Hermitian elements: identity."""
        return x

    def _jordan_core(self, x: DenseArray, y: DenseArray) -> DenseArray:
        """Return the Hermitian Jordan product ``(xy + yx) / 2``."""
        xy = self.ops.matmul(x, y)
        yx = self.ops.matmul(y, x)
        return self.symmetrize((xy + yx) * 0.5)

    def _spectrum_core(self, x: DenseArray) -> DenseArray:
        """Return the Hermitian eigenvalue spectrum of ``x``."""
        self._check_unbatched_member(x)
        return self.ops.eigh(x)[0]

    def _spectral_decompose_core(self, x: DenseArray) -> Tuple[DenseArray, DenseArray]:
        """Return the Hermitian eigendecomposition ``(evals, evecs)``."""
        self._check_unbatched_member(x)
        return self.ops.eigh(x)

    def _from_spectrum_core(self, eigvals: DenseArray, frame: DenseArray) -> DenseArray:
        """Reconstruct a Hermitian element from eigenvalues and eigenvectors."""
        return self.eig_to_dense(eigvals, frame)

    # A LowRankElement U diag(d) U* of this space enters membership, inner products, norms and
    # traces through its factors, never densified: SDP methods keep the factorization. The
    # Frobenius geometry is fixed, so the factored formulas are exact; d may be indefinite and
    # U non-orthogonal. Other operations take dense members (call ``densify()``).

    def _check_member(self, x: Any) -> None:
        from .._element import LowRankElement  # lazy: _element imports this module

        if isinstance(x, LowRankElement):
            # Its factors were checked when it was built; only the space must match.
            if x.space != self:
                raise SpaceValidationError(f"LowRankElement of {x.space!r} is not in {self!r}.")
            return
        super()._check_member(x)

    def _inner_core(self, x: Any, y: Any) -> Any:
        from .._element import LowRankElement

        ops = self.ops
        x_low, y_low = isinstance(x, LowRankElement), isinstance(y, LowRankElement)
        if not (x_low or y_low):
            return super()._inner_core(x, y)
        if x_low and y_low:
            return _pair_low_rank(ops, x, y, self.n)
        low, dense = (x, y) if x_low else (y, x)
        # tr(U D U* B) = sum_i d_i u_i* B u_i, real because B is Hermitian.
        quad = ops.einsum("ji,jk,ki->i", ops.conj(low.U), dense, low.U)
        return ops.real(quad) @ low.d

    def _norm_core(self, x: Any) -> Any:
        # Signed weights can round ||L||^2 slightly below zero; the norm is of the clamp.
        squared = self._real_inner_core(x, x)
        return self.ops.sqrt(self.ops.maximum(squared, self.ops.zeros_like(squared)))

    def _trace_core(self, x: DenseArray) -> DenseArray:
        """Return the (real) trace as the diagonal sum, avoiding an eigendecomposition.

        ``'...ii->...'`` sums the trailing-two-axes diagonal and preserves leading
        batch axes; ``ops.trace``/``ops.diagonal`` default to the *first* two axes
        and are not batch-safe for ``(..., n, n)`` input.
        """
        from .._element import LowRankElement

        if isinstance(x, LowRankElement):
            # tr(U D U*) = sum_i d_i ||u_i||^2.
            return self.ops.sum(self.ops.abs(x.U) ** 2, axis=0) @ x.d
        self._check_unbatched_member(x)
        return self.ops.real(self.ops.einsum("...ii->...", x))

    def unit(self) -> DenseArray:
        """Return the Jordan identity: the ``n x n`` identity in the space dtype."""
        return self.ops.eye(self.n, dtype=self.dtype)

    def _unflatten_core(self, v: DenseArray) -> DenseArray:
        """Reshape dense coordinates and symmetrize the result."""
        vv = self._coerce_dense(v)
        X = vv.reshape(self.shape)
        return self.symmetrize(X)

    def _unflatten_batch_core(self, vs: DenseArray) -> DenseArray:
        return self.symmetrize(super()._unflatten_batch_core(vs))

    @checked_method(in_space="self")
    def psd_proj(self, x: DenseArray) -> DenseArray:
        """Project onto the PSD cone in Frobenius norm by clipping negative eigenvalues.

        Horn & Johnson, *Matrix Analysis*, 2nd ed., Thm 4.1.5 gives the unitary
        eigenbasis. The Frobenius norm is unitarily invariant, so in that basis the
        off-diagonal entries only add squared error and the optimal nonnegative
        diagonal entries are ``max(lambda_i, 0)``.
        """
        evals, evecs = self._spectral_decompose_core(x)
        evals = self.ops.maximum(evals, self.ops.zeros_like(evals))
        return self.eig_to_dense(evals, evecs)

    def eig_to_dense(self, evals: DenseArray, evecs: DenseArray) -> DenseArray:
        """Reconstruct a Hermitian matrix from eigenvalues and eigenvectors.

        The ``U diag(evals) U^*`` reconstruction is mathematically Hermitian but
        accumulates floating-point skew at the level of a few ULP, which a
        zero-tolerance Hermitian space would otherwise reject. Symmetrizing
        projects onto the Hermitian part (a no-op up to that skew) so the
        reconstruction is a valid member of this space.
        """
        # X = U diag(evals) U*, symmetrized to remove rounding skew.
        self.ctx.assert_dense(evals)
        self.ctx.assert_dense(evecs)
        X = self.ops.einsum("...ij,...j,...kj->...ik", evecs, evals, self.ops.conj(evecs))
        X = self.symmetrize(X)
        self._check_unbatched_member(X)
        return X

    def _spectral_apply_core(self, x: DenseArray, f: Callable[[DenseArray], DenseArray]) -> DenseArray:
        r"""
        Return :math:`f(X) = U \operatorname{diag}(f(\lambda)) U^*`, with ``f`` applied to the eigenvalues.

        Eigenvectors are kept: Higham, *Functions of Matrices*, Sec. 4.5.

        Parameters
        ----------
        x : DenseArray
            Hermitian matrix in this space.
        f : callable
            Real-valued scalar function applied elementwise to the spectrum,
            returning an array of the same shape; equal eigenvalues need equal images.

        Returns
        -------
        DenseArray
            The Hermitian matrix :math:`f(X)`.
        """
        # Transform the eigenvalues, keep the eigenvectors.
        evals, evecs = self._spectral_decompose_core(x)
        fevals = self._apply_entrywise(evals, f)

        return self.eig_to_dense(fevals, evecs)


def _herm_t(ops: Any, A: Any) -> Any:
    return ops.conj(ops.swapaxes(A, -1, -2))


def _stop_gradient(ops: Any, a: Any) -> Any:
    # ponytail: private, not a BackendOps method; promote it if a second caller appears.
    if ops.family == "jax":
        import jax
        return jax.lax.stop_gradient(a)
    return a.detach() if ops.family == "torch" else a


def _pair_low_rank(ops: Any, x: Any, y: Any, n: int) -> Any:
    """Frobenius pairing of two LowRankElements without forming an n x n matrix when r < n."""
    pair = lambda S1, S2: ops.sum(ops.real(ops.conj(S1) * S2))
    r1, r2 = x.d.shape[0], y.d.shape[0]
    if (r1 if x is y else r1 + r2) >= n:
        # Factors as wide as the space: the dense products are no larger, exact and smooth.
        S1 = (x.U * x.d) @ _herm_t(ops, x.U)
        return pair(S1, S1 if x is y else (y.U * y.d) @ _herm_t(ops, y.U))
    # Value: compress onto [U1 U2] = Q R and pair the small R_k D_k R_k*. The Gram form
    # sum d1_i d2_j |u1_i* u2_j|^2 cancels to zero for signed weights once a column norm
    # rounds (low-rank-signed-norm-cancellation).
    R = ops.xp.linalg.qr(x.U if x is y else ops.concatenate([x.U, y.U], axis=1))[1]  # reduced by default
    R1, R2 = (R, R) if x is y else (R[:, :r1], R[:, r1:])
    accurate = pair((R1 * x.d) @ _herm_t(ops, R1), (R2 * y.d) @ _herm_t(ops, R2))
    if ops.family not in ("jax", "torch"):
        return accurate  # no autodiff here, so no gradient path to supply
    # Gradient: the Gram form, the same function, since QR's derivative is NaN for dependent
    # columns (low-rank-qr-factor-gradient). Each weight scales its Gram factor before the
    # product, so a huge column with a tiny weight does not overflow. The value stays QR's:
    # stop(accurate) + (proxy - stop(proxy)) adds exactly zero to it.
    G = _herm_t(ops, x.U) @ y.U
    proxy = pair(x.d[:, None] * G, G * y.d[None, :])
    return _stop_gradient(ops, accurate) + (proxy - _stop_gradient(ops, proxy))
