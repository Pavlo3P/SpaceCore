from __future__ import annotations

from typing import Any, Callable, NamedTuple, Tuple

from ..._errors import CapabilityError
from ..checks import HermitianCheck, SpaceValidationError, SquareMatrixCheck
from ..base import EuclideanJordanAlgebraSpace, StarSpace
from ._dense_coordinate import DenseCoordinateSpace
from ..._checks import CheckLevel
from ..._checks import checked_method
from ...types import DenseArray
from ...contextual import Context


class Factors(NamedTuple):
    """
    A Hermitian matrix ``U diag(d) U*`` stored as its factors.

    Pass ``(U, d)`` to ``HermitianSpace.element`` to get an element in this representation.
    Inner products, norms and traces weight each factor before multiplying, as in
    ``(U1 D1)* U2``, so a huge column with a small weight is fine.

    Parameters
    ----------
    U : DenseArray
        Factor of shape ``(n, r)``.
    d : DenseArray
        Real weights of shape ``(r,)``.
    """

    U: Any
    d: Any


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
    ctx : Context, str, or None, optional
        Backend context.
    atol, rtol : float, optional
        Tolerances of the Hermitian check. When omitted, both are ``sqrt(eps)`` of the
        real dtype, so computed Hermitian matrices (``K R K^H``) pass despite rounding.
    enforce_herm : bool, optional
        Whether membership checks Hermitian structure at all.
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
        ctx: Context | str | None = None,
        *,
        atol: float | None = None,
        rtol: float | None = None,
        enforce_herm: bool = True,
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

    def _dense_only(self, *xs: Any) -> None:
        # Nothing densifies on its own: an operation without a factored formula says so.
        if any(isinstance(x, Factors) for x in xs):
            raise CapabilityError("This operation needs a dense member; call densify first.")

    def _jordan_core(self, x: DenseArray, y: DenseArray) -> DenseArray:
        """Return the Hermitian Jordan product ``(xy + yx) / 2``."""
        self._dense_only(x, y)
        xy = self.ops.matmul(x, y)
        yx = self.ops.matmul(y, x)
        return self.symmetrize((xy + yx) * 0.5)

    def _spectrum_core(self, x: DenseArray) -> DenseArray:
        """Return the Hermitian eigenvalue spectrum of ``x``."""
        self._dense_only(x)
        self._check_unbatched_member(x)
        return self.ops.eigh(x)[0]

    def _spectral_decompose_core(self, x: DenseArray) -> Tuple[DenseArray, DenseArray]:
        """Return the Hermitian eigendecomposition ``(evals, evecs)``."""
        self._dense_only(x)
        self._check_unbatched_member(x)
        return self.ops.eigh(x)

    def _from_spectrum_core(self, eigvals: DenseArray, frame: DenseArray) -> DenseArray:
        """Reconstruct a Hermitian element from eigenvalues and eigenvectors."""
        return self.eig_to_dense(eigvals, frame)

    # A member U diag(d) U* may be stored as its Factors. Membership, sums, scalings, inner
    # products, norms and traces work on the factors, never densified: SDP methods keep the
    # factorization. The Frobenius geometry is fixed, so the factored formulas are exact; d may
    # be indefinite and U non-orthogonal. Nothing forms the matrix unless asked: ``densify`` does,
    # and so does a sum with a dense member, whose result is dense anyway. A mapping's core
    # receives the factors as they are.

    def _payload(self, data: Any) -> Any:
        # A pair of factors (U, d) asks for the low-rank representation.
        return Factors(*data) if isinstance(data, tuple) else data

    def _convert_payload(self, payload: Any, target: Any) -> Any:
        if isinstance(payload, Factors):  # the weights stay real
            d = target.ops.asarray(payload.d, dtype=target.ops.real_dtype(target.dtype))
            return Factors(target.ctx.asarray(payload.U), d)
        return super()._convert_payload(payload, target)

    @checked_method(in_space="self", out_space="self", check_out=False)
    def densify(self, x: Any) -> Any:
        """Return the member as a dense matrix; a factored one is formed as ``U diag(d) U*``."""
        return self._densify_core(x)

    def _densify_core(self, x: Any) -> Any:
        if isinstance(x, Factors):
            return self.eig_to_dense(x.d, x.U)  # symmetrizes away the ULP skew
        return x

    def _flatten_core(self, x: Any) -> Any:
        if isinstance(x, Factors):
            # Coordinates need the matrix, and forming it is the caller's decision.
            raise CapabilityError("A factored member has no coordinates; call densify first.")
        return super()._flatten_core(x)

    def _check_member(self, x: Any) -> None:
        if not isinstance(x, Factors):
            return super()._check_member(x)
        ops = self.ops
        if not self._checks_at_least("cheap"):
            return
        # The space checks each part of the factored member: the shapes fit, and d is real.
        if not ops.is_dense(x.U) or not ops.is_dense(x.d):
            raise SpaceValidationError(f"Factors must be dense {ops.family} arrays.")
        if len(x.U.shape) != 2 or x.U.shape[0] != self.n or tuple(x.d.shape) != (x.U.shape[1],):
            raise SpaceValidationError(f"Factors U{tuple(x.U.shape)}, d{tuple(x.d.shape)} do not fit {self!r}.")
        real = ops.real_dtype(self.dtype)
        if ops.get_dtype(x.U) != self.dtype or ops.get_dtype(x.d) != real:
            raise SpaceValidationError(
                f"Factors need U of dtype {self.dtype} and real weights d of dtype {real}, "
                f"got {ops.get_dtype(x.U)} and {ops.get_dtype(x.d)}."
            )
        # That is the whole test, at every level: real d makes U diag(d) U* Hermitian for any U,
        # so the factors are checked as they are and the matrix is never formed. U need not be
        # orthonormal: a sum concatenates columns.

    def _add_core(self, x: Any, y: Any) -> Any:
        x_low, y_low = isinstance(x, Factors), isinstance(y, Factors)
        if x_low and y_low:
            # U1 D1 U1* + U2 D2 U2* = [U1 U2] diag(d1, d2) [U1 U2]*: the rank adds, nothing is formed.
            cat = self.ops.concatenate
            return Factors(cat((x.U, y.U), axis=-1), cat((x.d, y.d), axis=-1))
        # A dense operand makes the sum dense, so the factored one has to be formed for it.
        return super()._add_core(self._densify_core(x), self._densify_core(y))

    def _scale_core(self, a: Any, x: Any) -> Any:
        if not isinstance(x, Factors):
            return super()._scale_core(a, x)
        d, ops = a * x.d, self.ops
        # Only a concrete multiplier the scalar check has seen is proven real; drop the
        # zero imaginary part of its complex dtype. Unchecked or traced ones are not coerced.
        if self._checks_at_least("cheap") and ops._readable(a) and ops.is_complex_dtype(ops.get_dtype(d)):
            d = ops.real(d)
        return Factors(x.U, d)

    def _inner_core(self, x: Any, y: Any) -> Any:
        ops = self.ops
        x_low, y_low = isinstance(x, Factors), isinstance(y, Factors)
        if not (x_low or y_low):
            return super()._inner_core(x, y)
        if x_low and y_low:
            return _pair_low_rank(ops, x, y, self.n)
        low, dense = (x, y) if x_low else (y, x)
        # tr(U D U* B) = sum_i (d_i u_i)* B u_i, real because B is Hermitian; weighting first
        # keeps a huge column with a tiny weight from overflowing.
        return ops.sum(ops.real(ops.einsum("ji,jk,ki->i", ops.conj(low.U * low.d), dense, low.U)))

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
        if isinstance(x, Factors):
            # tr(U D U*) = sum_i d_i ||u_i||^2, weighted before squaring (no overflow).
            return self.ops.sum(self.ops.real(self.ops.conj(x.U * x.d) * x.U))
        self._check_unbatched_member(x)
        return self.ops.real(self.ops.einsum("...ii->...", x))

    def _unit_core(self) -> DenseArray:
        """Return the Jordan identity: the ``n x n`` identity in the space dtype."""
        return self.ops.eye(self.n, dtype=self.dtype)

    def _unflatten_core(self, v: DenseArray) -> DenseArray:
        """Reshape dense coordinates and symmetrize the result."""
        vv = self._coerce_dense(v)
        X = vv.reshape(self.shape)
        return self.symmetrize(X)

    def _unflatten_batch_core(self, vs: DenseArray) -> DenseArray:
        return self.symmetrize(super()._unflatten_batch_core(vs))

    @checked_method(in_space="self", out_space="self", check_out=False)  # eig_to_dense checks the result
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


def _pair_low_rank(ops: Any, x: Any, y: Any, n: int) -> Any:
    """Frobenius pairing of two factored members without forming an n x n matrix when r < n."""
    def pair(S1, S2):
        return ops.sum(ops.real(ops.conj(S1) * S2))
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
    # Gradient: the Gram form, the same function, since QR's derivative is NaN for dependent
    # columns (low-rank-qr-factor-gradient). Each weight scales its factor before the product:
    # an overflowing U1* U2 would put inf - inf = NaN into the straight-through value.
    def gram() -> Any:
        return pair(_herm_t(ops, x.U * x.d) @ y.U, _herm_t(ops, x.U) @ (y.U * y.d))
    return ops._straight_through(accurate, gram)
