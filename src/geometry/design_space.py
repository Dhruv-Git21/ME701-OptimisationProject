"""
Design-space definition and Bezier camber-line parameterisation.

The design variable is a continuous function γ(x), x ∈ [0,1], representing
the camber-line ordinate.  It is parameterised as a Bernstein–Bezier curve
controlled by N_CONTROL_POINTS scalar values — the calculus-of-variations
perspective discretised onto a finite basis.

Bezier formula (degree n = N-1):
    γ(t) = Σ_{j=0}^{n}  B(n,j) · (1-t)^(n-j) · t^j · p_j,   t ∈ [0,1]
where p_j are the control-point ordinates (design variables).
"""

import math
import numpy as np


class DesignSpace:
    """
    Holds design-space bounds and the Bezier camber-line generator.

    Parameters
    ----------
    n_control_points : int
        Number of Bezier control points.
    n_x_stations : int
        Number of chord-wise sampling points for γ(x).
    alpha_min, alpha_max : float
        Angle-of-attack bounds (degrees).
    h_min, h_max : float
        Ride-height bounds (mm).
    camber_min, camber_max : float
        Control-point value bounds (fraction of chord).
    """

    def __init__(
        self,
        n_control_points: int = 5,
        n_x_stations: int = 50,
        alpha_min: float = -5.0,
        alpha_max: float = 25.0,
        h_min: float = 40.0,
        h_max: float = 200.0,
        camber_min: float = -0.05,
        camber_max: float = 0.15,
    ) -> None:
        self.n_control_points = n_control_points
        self.x_stations = np.linspace(0.0, 1.0, n_x_stations)
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.h_min = h_min
        self.h_max = h_max
        self.camber_min = camber_min
        self.camber_max = camber_max

        # Precompute binomial coefficients for the Bezier basis
        n = n_control_points - 1
        self._binom = np.array([math.comb(n, j) for j in range(n + 1)], dtype=float)
        self._degree = n

    # ------------------------------------------------------------------

    def camber_from_control_points(self, control_points: np.ndarray) -> np.ndarray:
        """
        Evaluate γ(x) at self.x_stations via Bernstein–Bezier interpolation.

        Parameters
        ----------
        control_points : array-like, shape (n_control_points,)
            Bezier control-point ordinates.

        Returns
        -------
        gamma : np.ndarray, shape (n_x_stations,)
        """
        control_points = np.asarray(control_points, dtype=float)
        t = self.x_stations  # t ∈ [0,1]
        n = self._degree

        # Vectorised Bernstein evaluation
        # powers[j, i] = t[i]^j
        j_idx = np.arange(n + 1)[:, None]          # (n+1, 1)
        binom = self._binom[:, None]                # (n+1, 1)
        cp = control_points[:, None]                # (n+1, 1)

        t_pow = t[None, :] ** j_idx                 # (n+1, N_x)
        one_minus_t_pow = (1.0 - t[None, :]) ** (n - j_idx)

        basis = binom * one_minus_t_pow * t_pow     # (n+1, N_x)
        gamma = (cp * basis).sum(axis=0)            # (N_x,)
        return gamma

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (lower, upper) bound arrays of shape (n_control_points,)."""
        lb = np.full(self.n_control_points, self.camber_min)
        ub = np.full(self.n_control_points, self.camber_max)
        return lb, ub

    def scipy_bounds(self) -> list[tuple[float, float]]:
        """Return list of (lb, ub) tuples for scipy.optimize."""
        return [(self.camber_min, self.camber_max)] * self.n_control_points
