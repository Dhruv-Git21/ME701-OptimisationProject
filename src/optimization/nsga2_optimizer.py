"""
NSGA-II multi-objective optimiser using pymoo.

Wraps the pymoo NSGA-II algorithm and exposes a simple `.run()` API that
returns the Pareto-front designs and objective values.
"""

import logging
import time
import numpy as np

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.lhs import LHS
from pymoo.termination import get_termination
from pymoo.optimize import minimize as pymoo_minimize

from src.optimization.objectives import ObjectiveFunctionals
from src.geometry.design_space import DesignSpace

logger = logging.getLogger(__name__)


class _RearWingProblem(Problem):
    """pymoo Problem wrapper for the two-objective rear-wing problem."""

    def __init__(
        self,
        objectives: ObjectiveFunctionals,
        design_space: DesignSpace,
        alpha_nominal: float,
    ) -> None:
        lb, ub = design_space.bounds()
        super().__init__(
            n_var=design_space.n_control_points,
            n_obj=2,
            xl=lb,
            xu=ub,
            type_var=float,
        )
        self.objectives = objectives
        self.alpha_nominal = alpha_nominal

    def _evaluate(self, X: np.ndarray, out: dict, *args, **kwargs) -> None:
        f1 = np.empty(len(X))
        f2 = np.empty(len(X))
        for i, design_vars in enumerate(X):
            f1[i] = self.objectives.J_lift(design_vars, self.alpha_nominal)
            f2[i] = self.objectives.J_drag(design_vars, self.alpha_nominal)
        out["F"] = np.column_stack([f1, f2])


class NSGA2Optimizer:
    """
    Run NSGA-II on the rear-wing bi-objective problem.

    Parameters
    ----------
    objectives : ObjectiveFunctionals
    design_space : DesignSpace
    population_size : int
    generations : int
    crossover_prob : float
    crossover_eta : float
    mutation_eta : float
    seed : int
    alpha_nominal : float
    """

    def __init__(
        self,
        objectives: ObjectiveFunctionals,
        design_space: DesignSpace,
        population_size: int = 100,
        generations: int = 200,
        crossover_prob: float = 0.9,
        crossover_eta: float = 15.0,
        mutation_eta: float = 20.0,
        seed: int = 42,
        alpha_nominal: float = 15.0,
    ) -> None:
        self.objectives = objectives
        self.design_space = design_space
        self.population_size = population_size
        self.generations = generations
        self.crossover_prob = crossover_prob
        self.crossover_eta = crossover_eta
        self.mutation_eta = mutation_eta
        self.seed = seed
        self.alpha_nominal = alpha_nominal

    def run(self) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Execute NSGA-II.

        Returns
        -------
        designs : np.ndarray, shape (N_pareto, n_control_points)
        front   : np.ndarray, shape (N_pareto, 2)  — [J_L, J_D]
        elapsed : float  — wall time in seconds
        """
        logger.info(
            "NSGA-II: pop=%d  gen=%d  seed=%d",
            self.population_size,
            self.generations,
            self.seed,
        )

        problem = _RearWingProblem(
            self.objectives, self.design_space, self.alpha_nominal
        )

        algorithm = NSGA2(
            pop_size=self.population_size,
            sampling=LHS(),
            crossover=SBX(prob=self.crossover_prob, eta=self.crossover_eta),
            mutation=PM(eta=self.mutation_eta),
            eliminate_duplicates=True,
        )

        termination = get_termination("n_gen", self.generations)

        t0 = time.time()
        result = pymoo_minimize(
            problem,
            algorithm,
            termination,
            seed=self.seed,
            verbose=True,
            save_history=False,
        )
        elapsed = time.time() - t0

        designs = result.X
        front = result.F

        logger.info(
            "NSGA-II finished in %.1fs — %d Pareto points",
            elapsed,
            len(designs),
        )
        return designs, front, elapsed
