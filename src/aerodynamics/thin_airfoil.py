"""
Thin-airfoil theory with Prandtl ground-effect correction.

Implements the first rung of the model-fidelity ladder:
  - Prandtl thin-airfoil lift slope (2π per radian)
  - Camber-line contribution via mean slope of γ(x)
  - Ground-effect correction on induced drag (Prandtl image method)
  - Parasitic drag as a quadratic function of α
"""
from __future__ import annotations

import numpy as np


class ThinAirfoilModel:
    """
    Prandtl thin-airfoil theory with ground-effect corrections.

    Parameters
    ----------
    rho : float
        Air density (kg/m³).
    s_ref : float
        Reference planform area (m²).
    aspect_ratio : float
        Wing aspect ratio b²/S.
    cd_parasitic_base : float
        Minimum parasitic (zero-lift) drag coefficient.
    """

    def __init__(
        self,
        rho: float = 1.225,
        s_ref: float = 0.5,
        aspect_ratio: float = 4.0,
        cd_parasitic_base: float = 0.005,
    ) -> None:
        self.rho = rho
        self.s_ref = s_ref
        self.aspect_ratio = aspect_ratio
        self.cd_parasitic_base = cd_parasitic_base

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _camber_lift_slope(self, gamma: np.ndarray) -> float:
        """
        Effective angle-of-attack increment from camber-line γ(x).

        Uses the mean chord-wise slope ∂γ/∂x as the thin-airfoil correction:
            ΔCL_camber ≈ 2π · mean(dγ/dx)
        """
        dγ_dx = np.gradient(gamma)
        return float(np.mean(dγ_dx))

    def _cl(self, alpha_deg: float, camber_slope: float) -> float:
        """CL from thin-airfoil theory: CL = 2π(α + Δα_camber)."""
        alpha_rad = np.radians(alpha_deg)
        return 2.0 * np.pi * (alpha_rad + camber_slope)

    def _cd_induced(self, cl: float) -> float:
        """Induced drag: CDi = CL² / (π AR)."""
        return cl**2 / (np.pi * self.aspect_ratio)

    def _ground_effect_factor(self, h_mm: float, span: float = 1.0) -> float:
        """
        Prandtl ground-effect correction on induced drag.

        At h/b → 0  the factor → 0.5 (strong reduction in induced drag).
        At h/b → ∞  the factor → 1.0 (free-stream, no ground effect).

        Parameters
        ----------
        h_mm : float
            Ride height in millimetres.
        span : float
            Wing span in metres (default 1.0 m).
        """
        h_norm = (h_mm / 1000.0) / span
        h_norm = max(h_norm, 1e-6)
        if h_norm > 1.5:
            return 1.0
        return 0.5 + 0.5 * np.tanh(3.0 * (h_norm - 0.3))

    def _cd_parasitic(self, alpha_deg: float) -> float:
        """Parasitic drag: CD0 + quadratic α penalty."""
        return self.cd_parasitic_base + 0.1 * (alpha_deg**2) / 180.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute_forces(
        self,
        alpha: float,
        gamma: np.ndarray,
        h: float,
        v: float,
    ) -> tuple[float, float]:
        """
        Compute CL and CD for given operating point.

        Parameters
        ----------
        alpha : float
            Angle of attack (degrees).
        gamma : np.ndarray
            Camber-line ordinates γ(x) at the design-space x-stations.
        h : float
            Ride height (mm).
        v : float
            Flow speed (m/s) — unused here but kept for API consistency
            with higher-fidelity models on the fidelity ladder.

        Returns
        -------
        cl, cd : float
        """
        camber_slope = self._camber_lift_slope(gamma)
        cl = self._cl(alpha, camber_slope)
        ge_factor = self._ground_effect_factor(h)
        cd_induced = self._cd_induced(cl) * ge_factor
        cd = np.clip(self._cd_parasitic(alpha) + cd_induced, 1e-4, 0.5)
        return cl, cd
