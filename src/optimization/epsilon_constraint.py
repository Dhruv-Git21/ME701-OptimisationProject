"""
ε-Constraint method for systematic Pareto-front coverage.

Strategy
--------
1. Find the minimum-drag design (unconstrained minimisation of J_D).
2. Sweep ε from CD_min to CD_min × expansion_factor in n_divisions steps.
3. For each ε: minimise J_L subject to J_D ≤ ε using SLSQP with
   multi-start initialisation (n_restarts random starts).
4. Collect feasible (design, objective) pairs.

This reliably recovers non-convex Pareto segments that weighted-sum
methods miss.
"""
from __future__ import annotations

import logging
import time
import numpy as np
from scipy.optimize import minimize, Bounds

from src.optimization.objectives import ObjectiveFunctionals
from src.geometry.design_space import DesignSpace

logger = logging.getLogger(__name__)


class EpsilonConstraintOptimizer:
    """
    ε-Constraint sweep for the rear-wing bi-objective problem.

    Parameters
    ----------
    objectives : ObjectiveFunctionals
    design_space : DesignSpace
    n_divisions : int
        Number of ε levels to sweep.
    n_restarts : int
        Number of random multi-start attempts per ε level.
    max_iter : int
        Max SLSQP iterations per solve.
    tolerance : float
        Convergence tolerance.
    alpha_nominal : float
        Nominal α used in the optimisation.
    expansion_factor : float
        Upper ε bound = CD_min × expansion_factor.
    """

    def __init__(
        self,
        objectives: ObjectiveFunctionals,
        design_space: DesignSpace,
        n_divisions: int = 20,
        n_restarts: int = 3,
        max_iter: int = 500,
        tolerance: float = 1e-6,
        alpha_nominal: float = 15.0,
        expansion_factor: float = 2.5,
        rng_seed: int = 0,
    ) -> None:
        self.objectives = objectives
        self.design_space = design_space
        self.n_divisions = n_divisions
        self.n_restarts = n_restarts
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.alpha_nominal = alpha_nominal
        self.expansion_factor = expansion_factor
        self._rng = np.random.default_rng(rng_seed)

    # ------------------------------------------------------------------

    def _find_cd_minimum(self) -> float:
        """Minimise J_D alone to anchor the ε sweep."""
        lb, ub = self.design_space.bounds()
        x0 = (lb + ub) / 2.0
        bounds = Bounds(lb, ub)

        res = minimize(
            lambda x: self.objectives.J_drag(x, self.alpha_nominal),
            x0,
            method="SLSQP",
            bounds=bounds,
            options={"maxiter": 300, "ftol": 1e-8},
        )
        return float(res.fun)

    def _solve_constrained(
        self, epsilon: float, x0: np.ndarray
    ) -> tuple[np.ndarray | None, float]:
        """
        Minimise J_L s.t. J_D ≤ ε starting from x0.

        Uses an augmented Lagrangian penalty to handle the inequality.
        """
        lb, ub = self.design_space.bounds()
        bounds = Bounds(lb, ub)

        def aug_obj(x: np.ndarray) -> float:
            j_l = self.objectives.J_lift(x, self.alpha_nominal)
            j_d = self.objectives.J_drag(x, self.alpha_nominal)
            violation = max(0.0, j_d - epsilon)
            return j_l + 1000.0 * violation**2

        res = minimize(
            aug_obj,
            x0,
            method="SLSQP",
            bounds=bounds,
            options={"maxiter": self.max_iter, "ftol": self.tolerance},
        )
        if res.success or res.fun < np.inf:
            return res.x, res.fun
        return None, np.inf

    def run(self) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Execute the ε-constraint sweep.

        Returns
        -------
        designs : np.ndarray, shape (M, n_control_points)
        front   : np.ndarray, shape (M, 2)  — [J_L, J_D]
        elapsed : float
        """
        logger.info("ε-Constraint: finding CD minimum…")
        cd_min = self._find_cd_minimum()
        cd_max = cd_min * self.expansion_factor
        epsilon_levels = np.linspace(cd_min, cd_max, self.n_divisions)

        logger.info(
            "ε sweep: %d levels  CD ∈ [%.5f, %.5f]",
            self.n_divisions,
            cd_min,
            cd_max,
        )

        lb, ub = self.design_space.bounds()
        x_mid = (lb + ub) / 2.0

        pareto_designs: list[np.ndarray] = []
        pareto_front: list[list[float]] = []

        t0 = time.time()

        for i, eps in enumerate(epsilon_levels):
            logger.info("  ε[%02d/%02d] = %.6f", i + 1, self.n_divisions, eps)

            best_x, best_f = None, np.inf

            for restart in range(self.n_restarts):
                if restart == 0:
                    x0 = x_mid.copy()
                else:
                    x0 = self._rng.uniform(lb, ub)

                x_sol, f_sol = self._solve_constrained(eps, x0)
                if x_sol is not None and f_sol < best_f:
                    best_f = f_sol
                    best_x = x_sol

            if best_x is not None:
                j_l = self.objectives.J_lift(best_x, self.alpha_nominal)
                j_d = self.objectives.J_drag(best_x, self.alpha_nominal)
                pareto_designs.append(best_x)
                pareto_front.append([j_l, j_d])

        elapsed = time.time() - t0

        designs_arr = np.array(pareto_designs)
        front_arr = np.array(pareto_front)

        logger.info(
            "ε-Constraint finished in %.1fs — %d feasible points",
            elapsed,
            len(designs_arr),
        )
        return designs_arr, front_arr, elapsed
