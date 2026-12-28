"""Take a projected step on a Hermitian matrix stored in signed low-rank form."""
import numpy as np

import spacecore as sc
from spacecore._checks import _call_method_body


class PSDCone(sc.Set):
    _fields = ("ambient", "check_level")
    is_convex = True

    def _project_core(self, x):
        return _call_method_body(self.ambient, "psd_proj", x)


def test_low_rank_step_then_psd_projection():
    H = sc.HermitianSpace(2, ctx=sc.Context(sc.NumpyOps(), np.complex128))
    u = np.array([[1.], [1j]]) / np.sqrt(2)
    v = u.conj()
    state = H.element((u, np.array([3.])))
    gradient = H.element((v, np.array([2.])))
    step = .5
    trial = state - step * gradient
    assert trial.space == H and isinstance(trial.value, sc.Factors)
    dense = H.densify(trial)
    np.testing.assert_allclose(dense.value, 3 * u @ u.conj().T - v @ v.conj().T)

    result = sc.IndicatorFunctional(PSDCone(H)).prox(dense, step)
    assert result.space == H
    # The columns u and v are orthonormal; projection keeps only the u component.
    np.testing.assert_allclose(result.value, 3 * u @ u.conj().T, atol=1e-14)
    np.testing.assert_allclose(np.linalg.eigvalsh(result.value), [0., 3.], atol=1e-14)
