"""Take a projected step on a Hermitian matrix stored in signed low-rank form."""
import numpy as np

import spacecore as sc


class PSDCone(sc.Set):
    _fields = ("ambient", "check_level")
    is_convex = True

    def _project_core(self, x):
        return self.ambient.psd_proj(x)


def test_low_rank_step_then_psd_projection():
    H = sc.HermitianSpace(2, ctx=sc.Context(sc.NumpyOps(), np.complex128))
    u = np.array([[1.], [1j]]) / np.sqrt(2)
    v = u.conj()
    state = sc.LowRankElement(H, u, np.array([3.]))
    gradient = sc.LowRankElement(H, v, np.array([2.]))
    step = .5
    trial = state - step * gradient
    assert isinstance(trial, sc.LowRankElement)
    np.testing.assert_allclose(trial.densify(), 3 * u @ u.conj().T - v @ v.conj().T)

    result = sc.IndicatorFunctional(PSDCone(H)).prox(trial.densify(), step)
    # The columns u and v are orthonormal; projection keeps only the u component.
    np.testing.assert_allclose(result, 3 * u @ u.conj().T, atol=1e-14)
    np.testing.assert_allclose(np.linalg.eigvalsh(result), [0., 3.], atol=1e-14)
