"""
Snapshot generator for POD ROM training.

Builds a snapshot matrix by evaluating the aerodynamic model at a
Latin-Hypercube sample of design variables crossed with a structured
sweep of operating conditions (α, h).

Snapshot vector s_i = [CL, CD] at parameter point (α, h, p_1…p_N).
"""

import logging
import numpy as np
from scipy.stats import qmc

from src.geometry.design_space import DesignSpace
from src.aerodynamics.thin_airfoil import ThinAirfoilModel

logger = logging.getLogger(__name__)


class SnapshotGenerator:
    """
    Generate (snapshots, parameters) pairs for POD training.

    Parameters
    ----------
    design_space : DesignSpace
    aero_model : ThinAirfoilModel
    n_design_samples : int
        Number of LHS design-variable samples.
    n_alphas : int
        Number of evenly-spaced α values within [alpha_min, alpha_max].
    n_heights : int
        Number of evenly-spaced h values within [h_min, h_max].
    random_seed : int
    """

    def __init__(
        self,
        design_space: DesignSpace,
        aero_model: ThinAirfoilModel,
        n_design_samples: int = 80,
        n_alphas: int = 10,
        n_heights: int = 6,
        random_seed: int = 42,
    ) -> None:
        self.design_space = design_space
        self.aero_model = aero_model
        self.n_design_samples = n_design_samples
        self.n_alphas = n_alphas
        self.n_heights = n_heights
        self.random_seed = random_seed

    def generate(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Build snapshot and parameter matrices.

        Returns
        -------
        snapshots : np.ndarray, shape (N_total, 2)
            Each row is [CL, CD].
        parameters : np.ndarray, shape (N_total, 2 + n_control_points)
            Each row is [α, h, p_1, …, p_N].
        """
        ds = self.design_space

        # Latin Hypercube in [0,1]^N then rescale
        sampler = qmc.LatinHypercube(d=ds.n_control_points, seed=self.random_seed)
        unit_samples = sampler.random(n=self.n_design_samples)
        design_samples = (
            ds.camber_max - ds.camber_min
        ) * unit_samples + ds.camber_min  # (n_design_samples, N_cp)

        alphas = np.linspace(ds.alpha_min, ds.alpha_max, self.n_alphas)
        heights = np.linspace(ds.h_min, ds.h_max, self.n_heights)

        total = self.n_design_samples * self.n_alphas * self.n_heights
        logger.info(
            "Generating %d snapshots "
            "(%d designs × %d alphas × %d heights)…",
            total,
            self.n_design_samples,
            self.n_alphas,
            self.n_heights,
        )

        snapshots: list[list[float]] = []
        parameters: list[list[float]] = []

        for i, cp in enumerate(design_samples):
            if i % 20 == 0:
                logger.info("  Snapshot progress: design %d / %d", i, self.n_design_samples)

            gamma = ds.camber_from_control_points(cp)

            for alpha in alphas:
                for h in heights:
                    cl, cd = self.aero_model.compute_forces(
                        alpha=alpha, gamma=gamma, h=h, v=30.0
                    )
                    snapshots.append([cl, cd])
                    parameters.append([alpha, h] + list(cp))

        snapshots_arr = np.array(snapshots)
        params_arr = np.array(parameters)

        logger.info(
            "Snapshots complete — CL ∈ [%.3f, %.3f]  CD ∈ [%.4f, %.4f]",
            snapshots_arr[:, 0].min(),
            snapshots_arr[:, 0].max(),
            snapshots_arr[:, 1].min(),
            snapshots_arr[:, 1].max(),
        )
        return snapshots_arr, params_arr
