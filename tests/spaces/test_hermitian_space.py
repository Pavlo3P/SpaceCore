"""Tests for :class:`spacecore.HermitianSpace`.

Checklist item 15:

* Construction: ``n`` property, ``shape = (n, n)``, ``size = n*n``.
* Hermitian membership check rejects non-Hermitian, accepts Hermitian.
* ``symmetrize`` produces a strictly Hermitian element from any input.
* ``star = conj-transpose``.
* ``jordan(x, y) = (x·y + y·x) / 2``.
* ``spectrum`` / ``spectral_decompose`` via ``eigh``, ``from_spectrum`` reconstructs.
* ``psd_proj`` projects onto the PSD cone (eigvals ≥ 0).
* ``unflatten`` returns a square Hermitian matrix.
* ``eig_to_dense`` reconstructs from eigendecomposition.
"""
from __future__ import annotations

import numpy as np
import pytest

import spacecore as sc

from tests._helpers import has_jax, jax_complex_dtype, to_numpy


# ===========================================================================
# Construction
# ===========================================================================
class TestConstruction:
    @pytest.mark.covers("HermitianSpace.n")
    def test_n_property_and_shape(self, numpy_complex_ctx):
        H = sc.HermitianSpace(3, ctx=numpy_complex_ctx)
        assert H.n == 3
        assert H.shape == (3, 3)
        assert H.size == 9

    def test_is_jordan_star_inner_product_space(self, numpy_ctx):
        H = sc.HermitianSpace(2, ctx=numpy_ctx)
        assert isinstance(H, sc.HermitianSpace)
        assert isinstance(H, sc.StarSpace)
        assert isinstance(H, sc.JordanAlgebraSpace)
        assert isinstance(H, sc.InnerProductSpace)
        assert isinstance(H, sc.EuclideanJordanAlgebraSpace)


# ===========================================================================
# Scalar field — closed under real scaling only
# ===========================================================================
class TestScalarField:
    """``Herm(n)`` has complex *entries* but is a **real** vector space.

    ``(aH)* = conj(a) H``, so Hermitian structure survives real scaling only;
    ``i H`` is anti-Hermitian. ``field`` reports the entry dtype (used by
    equality and repr), ``scalar_field`` reports what the space is closed under.
    """

    def test_complex_dtype_still_has_real_scalar_field(self, numpy_complex_ctx):
        H = sc.HermitianSpace(2, ctx=numpy_complex_ctx)
        assert H.field == "complex"
        assert H.scalar_field == "real"

    def test_real_dtype_agrees_on_both(self, numpy_ctx):
        H = sc.HermitianSpace(2, ctx=numpy_ctx)
        assert H.field == "real"
        assert H.scalar_field == "real"

    def test_coordinate_space_scalar_field_defaults_to_field(self, numpy_complex_ctx):
        X = sc.DenseVectorSpace((3,), ctx=numpy_complex_ctx)
        assert X.scalar_field == X.field == "complex"

    def test_real_scaling_stays_in_the_space(self, numpy_complex_ctx):
        H = sc.HermitianSpace(2, ctx=numpy_complex_ctx)
        x = numpy_complex_ctx.asarray([[1 + 0j, 2 - 1j], [2 + 1j, 3 + 0j]])
        out = H.scale(2.0, H.element(x))
        H.check_member(out.value)
        assert np.allclose(to_numpy(out.value), 2.0 * to_numpy(x))

    @pytest.mark.parametrize("bad", [1j, 2 + 3j, np.complex128(1j)])
    def test_non_real_scaling_is_rejected(self, numpy_complex_ctx, bad):
        """The failure is caught at the source, not at a later membership check."""
        H = sc.HermitianSpace(2, ctx=numpy_complex_ctx)
        x = numpy_complex_ctx.asarray([[1 + 0j, 2 - 1j], [2 + 1j, 3 + 0j]])
        with pytest.raises(sc.SpaceValidationError, match="over ℝ"):
            H.scale(bad, H.element(x))

    def test_non_real_batch_scaling_is_rejected(self, numpy_complex_ctx):
        H = sc.HermitianSpace(2, ctx=numpy_complex_ctx)
        x = numpy_complex_ctx.asarray([[[1 + 0j, 2 - 1j], [2 + 1j, 3 + 0j]]])
        with pytest.raises(sc.SpaceValidationError, match="over ℝ"):
            H.scale_batch(1j, H.stacked(1).element(x))

    def test_complex_scalar_really_would_have_left_the_space(self, numpy_complex_ctx):
        """Pins the reason for the guard: the unchecked product is not Hermitian."""
        H = sc.HermitianSpace(2, ctx=numpy_complex_ctx)
        x = numpy_complex_ctx.asarray([[1 + 0j, 2 - 1j], [2 + 1j, 3 + 0j]])
        assert not H.is_hermitian(1j * to_numpy(x))

    def test_check_level_none_opts_out(self, numpy_complex_ctx):
        """Consistent with every other membership check: ``"none"`` disables it."""
        H = sc.HermitianSpace(2, ctx=numpy_complex_ctx, check_level="none")
        x = numpy_complex_ctx.asarray([[1 + 0j, 2 - 1j], [2 + 1j, 3 + 0j]])
        assert np.allclose(to_numpy(H.scale(1j, H.element(x)).value), 1j * to_numpy(x))


# ===========================================================================
# Membership + symmetrize
# ===========================================================================
class TestMembershipAndSymmetrize:
    def test_hermitian_input_passes_membership(self, numpy_complex_ctx):
        H = sc.HermitianSpace(2, ctx=numpy_complex_ctx)
        good = numpy_complex_ctx.asarray([[1 + 0j, 2 - 1j], [2 + 1j, 3 + 0j]])
        H.check_member(good)

    def test_non_hermitian_input_rejected(self, numpy_complex_ctx):
        H = sc.HermitianSpace(2, ctx=numpy_complex_ctx)
        bad = numpy_complex_ctx.asarray([[1 + 0j, 2 + 1j], [2 + 1j, 3 + 0j]])
        with pytest.raises(Exception, match="(?i)hermitian"):
            H.check_member(bad)

    def test_symmetrize_makes_membership_pass(self, numpy_complex_ctx):
        H = sc.HermitianSpace(2, ctx=numpy_complex_ctx)
        bad = numpy_complex_ctx.asarray([[1 + 0j, 2 + 1j], [2 + 1j, 3 + 0j]])
        sym = H.symmetrize(bad)
        H.check_member(sym)

    @pytest.mark.covers("HermitianSpace.symmetrize")
    def test_symmetrize_on_already_hermitian_is_identity(self, numpy_complex_ctx):
        H = sc.HermitianSpace(2, ctx=numpy_complex_ctx)
        good = numpy_complex_ctx.asarray([[1 + 0j, 2 - 1j], [2 + 1j, 3 + 0j]])
        np.testing.assert_allclose(H.symmetrize(good), good)


# ===========================================================================
# star: conj-transpose
# ===========================================================================
class TestStar:
    def test_star_is_conj_transpose(self, numpy_complex_ctx):
        H = sc.HermitianSpace(2, ctx=numpy_complex_ctx)
        A = numpy_complex_ctx.asarray([[1 + 0j, 2 - 1j], [2 + 1j, 3 + 0j]])
        np.testing.assert_allclose(H.star(H.element(A)).value, np.conj(to_numpy(A).T))


# ===========================================================================
# jordan = (x·y + y·x) / 2
# ===========================================================================
class TestJordan:
    def test_jordan_is_anticommutator_half(self, numpy_ctx):
        H = sc.HermitianSpace(2, ctx=numpy_ctx)
        A = H.symmetrize(numpy_ctx.asarray([[1.0, 0.5], [0.5, 2.0]]))
        B = H.symmetrize(numpy_ctx.asarray([[3.0, -1.0], [-1.0, 4.0]]))
        expected = (to_numpy(A) @ to_numpy(B) + to_numpy(B) @ to_numpy(A)) / 2.0
        np.testing.assert_allclose(H.jordan(H.element(A), H.element(B)).value, expected)


# ===========================================================================
# Spectrum / spectral_decompose / from_spectrum / eig_to_dense
# ===========================================================================
class TestSpectrum:
    def test_spectral_decompose_eigenvalues_match_eigvalsh(self, numpy_ctx):
        H = sc.HermitianSpace(2, ctx=numpy_ctx)
        x = numpy_ctx.asarray([[1.0, 0.0], [0.0, -2.0]])
        evals, _ = H.spectral_decompose(H.element(x))
        np.testing.assert_allclose(np.sort(to_numpy(evals)), [-2.0, 1.0])

    def test_spectral_decompose_reconstruction(self):
        """A·v_i = λ_i·v_i identity. Run at check_level=none to avoid
        the strict Hermitian membership gate on the reconstructed matrix.
        """
        ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
        H = sc.HermitianSpace(3, ctx=ctx, check_level="none")
        rng = np.random.default_rng(0)
        A = H.symmetrize(ctx.asarray(rng.standard_normal((3, 3))))
        evals, evecs = H.spectral_decompose(H.element(A))
        recon = H.from_spectrum(evals, evecs)
        np.testing.assert_allclose(recon.value, A, atol=1e-10)

    @pytest.mark.covers("HermitianSpace.eig_to_dense")
    def test_eig_to_dense_reconstructs_via_independent_formula(self):
        """``eig_to_dense(λ, V)`` equals the independent ``V diag(λ) Vᴴ``.

        Compared against a NumPy reconstruction rather than ``from_spectrum``
        (which merely delegates to ``eig_to_dense``, so that comparison was a
        tautology) — this genuinely verifies the reconstruction einsum and
        eigenvector handling.
        """
        ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
        H = sc.HermitianSpace(3, ctx=ctx, check_level="none")
        rng = np.random.default_rng(1)
        A = H.symmetrize(ctx.asarray(rng.standard_normal((3, 3))))
        evals, evecs = H.spectral_decompose(H.element(A))
        via_eig = to_numpy(H.eig_to_dense(evals, evecs))
        V = to_numpy(evecs)
        independent = V @ np.diag(to_numpy(evals)) @ V.conj().T
        np.testing.assert_allclose(via_eig, independent, atol=1e-10)
        # And it reconstructs the original Hermitian matrix.
        np.testing.assert_allclose(via_eig, to_numpy(A), atol=1e-10)


# ===========================================================================
# psd_proj
# ===========================================================================
class TestPsdProj:
    def test_psd_proj_yields_nonneg_spectrum(self, numpy_ctx):
        H = sc.HermitianSpace(2, ctx=numpy_ctx)
        x = H.symmetrize(numpy_ctx.asarray([[1.0, 0.0], [0.0, -2.0]]))
        y = H.psd_proj(H.element(x))
        evals = np.linalg.eigvalsh(to_numpy(y.value))
        assert evals.min() >= -1e-8

    def test_psd_proj_is_idempotent_on_psd_input(self):
        """psd_proj is a projector — applying it twice equals once."""
        ctx = sc.Context(sc.NumpyOps(), dtype=np.float64)
        H = sc.HermitianSpace(2, ctx=ctx, check_level="none")
        # SPD input
        M = ctx.asarray([[2.0, 0.5], [0.5, 3.0]])
        A = H.symmetrize(M)
        once = H.psd_proj(H.element(A))
        twice = H.psd_proj(once)
        np.testing.assert_allclose(to_numpy(twice.value), to_numpy(once.value), atol=1e-10)


# ===========================================================================
# Unflatten
# ===========================================================================
class TestUnflatten:
    def test_unflatten_returns_square_matrix(self, numpy_ctx):
        H = sc.HermitianSpace(3, ctx=numpy_ctx)
        v = numpy_ctx.asarray(np.arange(9.0))
        M = H.unflatten(v)
        assert to_numpy(M.value).shape == (3, 3)


# ===========================================================================
# Conversion
# ===========================================================================
class TestConvert:
    def test_convert_uses_target_dtype(self, numpy_complex_ctx):
        H = sc.HermitianSpace(2, ctx=numpy_complex_ctx)
        dst = sc.Context(sc.NumpyOps(), dtype=np.complex64)
        K = H.convert(dst)
        assert K.dtype == np.dtype(np.complex64)
        assert K.shape == (2, 2)

    def test_convert_preserves_euclidean_geometry(self, numpy_ctx, numpy_f32_ctx):
        H = sc.HermitianSpace(2, ctx=numpy_ctx)
        K = H.convert(numpy_f32_ctx)
        assert K.is_euclidean is True
        assert type(K.geometry) is sc.EuclideanInnerProduct

    @pytest.mark.skipif(not has_jax(), reason="jax is not installed")
    def test_convert_to_jax(self):
        dt = jax_complex_dtype()
        H = sc.HermitianSpace(2, ctx=sc.Context(sc.NumpyOps(), dtype=dt))
        K = H.convert(sc.Context(sc.JaxOps(), dtype=dt))
        assert K.ctx.ops.family == "jax"


@pytest.mark.regression("torch-psd-projection")
@pytest.mark.covers("HermitianSpace.psd_proj")
def test_torch_complex_psd_projection():
    torch = pytest.importorskip("torch")
    H = sc.HermitianSpace(2, ctx=sc.Context(sc.TorchOps(), torch.complex128))
    matrix = H.ctx.asarray([[0, 1j], [-1j, 0]])
    projected = H.psd_proj(H.element(matrix))
    torch.testing.assert_close(projected.value, (H.unit().value + matrix) / 2)


@pytest.mark.regression("hermitian-batching")
@pytest.mark.covers("HermitianSpace.unflatten_batch", "DenseLinOp.vapply")
def test_dense_coordinate_batch_projects_each_hermitian_member(numpy_complex_ctx):
    ctx = numpy_complex_ctx
    X = sc.DenseCoordinateSpace((2, 2), ctx)
    H = sc.HermitianSpace(2, ctx=ctx)
    P = sc.DenseLinOp(ctx.asarray(np.eye(4).reshape((2, 2) * 2)), X, H)
    x = ctx.asarray([[[0, 1], [0, 0]], [[2j, -3j], [1, 4]]])
    expected = (x + x.conj().swapaxes(-1, -2)) / 2
    np.testing.assert_allclose(P.vapply(X.stacked(2).element(x)).value, expected)
    np.testing.assert_allclose(H.unflatten_batch(x.reshape(2, 4)).value, expected)


@pytest.mark.regression("hermitian-default-tolerance-rejects-rounding")
def test_default_tolerance_accepts_computed_hermitian_products():
    # K R K^H is Hermitian in exact arithmetic; its rounding asymmetry must not be rejected,
    # while an explicit zero tolerance stays exact and a non-Hermitian matrix is still rejected.
    ctx = sc.Context(sc.NumpyOps(), np.complex128)
    rng = np.random.default_rng(1)
    K = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    product = K @ (K + K.conj().T) @ K.conj().T
    sc.HermitianSpace(4, ctx=ctx).check_member(ctx.asarray(product))
    with pytest.raises(sc.SpaceValidationError):
        sc.HermitianSpace(4, ctx=ctx).check_member(ctx.asarray(K))
    if np.max(np.abs(product - product.conj().T)) > 0:
        with pytest.raises(sc.SpaceValidationError):
            sc.HermitianSpace(4, atol=0.0, rtol=0.0, ctx=ctx).check_member(ctx.asarray(product))
