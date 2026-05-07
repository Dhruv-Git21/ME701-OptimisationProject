"""
Multi-objective functionals.

Both objectives are integrated over the operating envelope using
a Gaussian mixture weight w(v) that reflects the real-world usage profile
across urban, highway, and track regimes.

  J_L[γ, α] = -∫_{v_min}^{v_max}  w(v) · CL(γ, α, v, h) dv   (minimise → maximise lift)
  J_D[γ, α] =  ∫_{v_min}^{v_max}  w(v) · CD(γ, α, v, h) dv   (minimise drag)

Both calls forward to the POD ROM for fast evaluation.
"""

import logging
import numpy as np
from scipy.integrate import quad

from src.rom.pod_rom import PODROM

logger = logging.getLogger(__name__)


class ObjectiveFunctionals:
    """
    Compute J_L and J_D for a given design and angle of attack.

    Parameters
    ----------
    rom : PODROM
        Trained surrogate model.
    v_min, v_max : float
        Operating velocity bounds (m/s).
    urban_center, highway_center, track_center : float
        Gaussian centres for the three regimes.
    urban_weight, highway_weight, track_weight : float
        Mixing weights (should sum to ~1).
    gaussian_width : float
        Variance of each Gaussian component.
    h_nominal : float
        Nominal ride height used during optimisation (mm).
    quad_limit : int
        Maximum sub-intervals for scipy.integrate.quad.
    """

    def __init__(
        self,
        rom: PODROM,
        v_min: float = 5.0,
        v_max: float = 80.0,
        urban_center: float = 15.0,
        highway_center: float = 32.0,
        track_center: float = 65.0,
        urban_weight: float = 0.3,
        highway_weight: float = 0.4,
        track_weight: float = 0.3,
        gaussian_width: float = 50.0,
        h_nominal: float = 100.0,
        quad_limit: int = 50,
    ) -> None:
        self.rom = rom
        self.v_min = v_min
        self.v_max = v_max
        self._centers = np.array([urban_center, highway_center, track_center])
        self._weights = np.array([urban_weight, highway_weight, track_weight])
        self._sigma2 = gaussian_width
        self.h_nominal = h_nominal
        self.quad_limit = quad_limit

    # ------------------------------------------------------------------

    def _envelope_weight(self, v: float) -> float:
        """Gaussian-mixture weight at speed v."""
        gaussians = np.exp(-((v - self._centers) ** 2) / self._sigma2)
        return float(np.dot(self._weights, gaussians))

    def _forces_at(self, design_vars: np.ndarray, alpha: float, v: float) -> tuple[float, float]:
        """Query the ROM for (CL, CD) at a single operating point."""
        params = np.concatenate([[alpha, self.h_nominal], design_vars]).reshape(1, -1)
        cl_arr, cd_arr = self.rom.predict_forces(params)
        return float(cl_arr[0]), float(cd_arr[0])

    # ------------------------------------------------------------------

    def J_lift(self, design_vars: np.ndarray, alpha: float) -> float:
        """
        J_L = -∫ w(v) CL dv   (negative so we minimise to maximise lift).
        """
        def integrand(v: float) -> float:
            cl, _ = self._forces_at(design_vars, alpha, v)
            return self._envelope_weight(v) * cl

        result, _ = quad(
            integrand, self.v_min, self.v_max,
            epsabs=1e-4, epsrel=1e-4, limit=self.quad_limit,
        )
        return -result

    def J_drag(self, design_vars: np.ndarray, alpha: float) -> float:
        """
        J_D = ∫ w(v) CD dv
        """
        def integrand(v: float) -> float:
            _, cd = self._forces_at(design_vars, alpha, v)
            return self._envelope_weight(v) * cd

        result, _ = quad(
            integrand, self.v_min, self.v_max,
            epsabs=1e-4, epsrel=1e-4, limit=self.quad_limit,
        )
        return result

    def evaluate_both(
        self, design_vars: np.ndarray, alpha: float
    ) -> tuple[float, float]:
        """Return (J_L, J_D) with a single call — reuses the same integral grid."""
        j_lift = self.J_lift(design_vars, alpha)
        j_drag = self.J_drag(design_vars, alpha)
        return j_lift, j_drag
