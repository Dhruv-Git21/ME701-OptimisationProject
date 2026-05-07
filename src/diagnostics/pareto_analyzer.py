"""
Pareto-structure diagnostics.

Analyses the topology and trade-off structure of a Pareto front:
  - Convexity / non-convexity via ConvexHull test
  - Knee-point detection using the normalised distance metric
  - Local trade-off rates dJ_D / dJ_L along the sorted front
  - Merging and deduplicating two Pareto fronts (NSGA-II + ε-constraint)
"""

import logging
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist, squareform

logger = logging.getLogger(__name__)


class ParetoAnalyzer:
    """
    Characterise the structure of a Pareto front.

    Parameters
    ----------
    front : np.ndarray, shape (N, 2)
        Objective values [J_L, J_D].
    designs : np.ndarray, shape (N, n_cp)
        Corresponding design variables.
    """

    def __init__(self, front: np.ndarray, designs: np.ndarray) -> None:
        self.front = np.asarray(front)
        self.designs = np.asarray(designs)
        self.n_points = len(front)

        sort_idx = np.argsort(self.front[:, 0])
        self.sorted_front = self.front[sort_idx]
        self.sorted_designs = self.designs[sort_idx]

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def convexity(self) -> dict:
        """
        Test whether the Pareto front is convex.

        Returns
        -------
        dict with keys:
            conclusion : str — 'Convex' or 'Non-Convex'
            hull_fraction : float — fraction of points on the convex hull
        """
        if self.n_points < 3:
            return {"conclusion": "Insufficient points", "hull_fraction": 1.0}
        try:
            hull = ConvexHull(self.front)
            hull_frac = len(hull.vertices) / self.n_points
            is_convex = len(hull.vertices) == self.n_points
            return {
                "conclusion": "Convex" if is_convex else "Non-Convex",
                "hull_fraction": hull_frac,
                "n_hull_vertices": len(hull.vertices),
            }
        except Exception as exc:
            logger.warning("ConvexHull failed: %s", exc)
            return {"conclusion": "Unknown", "hull_fraction": float("nan")}

    def knee_points(self, top_percentile: float = 10.0) -> np.ndarray:
        """
        Detect knee points on the normalised front.

        Uses the perpendicular distance from the line connecting both
        extremes of the normalised Pareto front.

        Parameters
        ----------
        top_percentile : float
            Points in the top `top_percentile`% of distances are labelled
            as knees.

        Returns
        -------
        indices : np.ndarray of int — indices into sorted_front
        """
        f = self.sorted_front.copy()
        f_min = f.min(axis=0)
        f_range = f.max(axis=0) - f_min + 1e-10
        f_norm = (f - f_min) / f_range  # normalise to [0,1]²

        # Direction vector of the extreme-point line
        start, end = f_norm[0], f_norm[-1]
        line_vec = end - start
        line_len = np.linalg.norm(line_vec) + 1e-10
        line_unit = line_vec / line_len

        # Perpendicular distance from the line for each point
        distances = np.array([
            np.linalg.norm(
                (f_norm[i] - start) - np.dot(f_norm[i] - start, line_unit) * line_unit
            )
            for i in range(len(f_norm))
        ])

        threshold = np.percentile(distances, 100.0 - top_percentile)
        return np.where(distances >= threshold)[0]

    def trade_off_rates(self) -> np.ndarray:
        """
        Compute local trade-off rates dJ_D / dJ_L along the sorted front.

        Returns
        -------
        rates : np.ndarray, shape (N-1,)
            Positive rate means drag increases with more lift — the expected
            aerodynamic trade-off.
        """
        f = self.sorted_front
        dj_l = np.diff(f[:, 0])
        dj_d = np.diff(f[:, 1])

        with np.errstate(divide="ignore", invalid="ignore"):
            rates = np.where(np.abs(dj_l) > 1e-10, dj_d / dj_l, np.nan)
        return rates

    def summary(self) -> dict:
        """Return a dictionary of all diagnostic results."""
        conv = self.convexity()
        knees = self.knee_points()
        rates = self.trade_off_rates()
        finite_rates = rates[np.isfinite(rates)]

        cl_values = -self.front[:, 0]   # CL = -J_L
        cd_values = self.front[:, 1]
        ld_values = cl_values / (cd_values + 1e-10)

        return {
            "n_points": self.n_points,
            "convexity": conv,
            "knee_indices": knees.tolist(),
            "n_knees": len(knees),
            "trade_off_mean": float(finite_rates.mean()) if len(finite_rates) else float("nan"),
            "trade_off_std": float(finite_rates.std()) if len(finite_rates) else float("nan"),
            "cl_range": [float(cl_values.min()), float(cl_values.max())],
            "cd_range": [float(cd_values.min()), float(cd_values.max())],
            "best_ld": float(ld_values.max()),
            "max_cl": float(cl_values.max()),
            "min_cd": float(cd_values.min()),
        }

    # ------------------------------------------------------------------
    # Static utility: merge two fronts
    # ------------------------------------------------------------------

    @staticmethod
    def merge_fronts(
        designs_a: np.ndarray,
        front_a: np.ndarray,
        designs_b: np.ndarray,
        front_b: np.ndarray,
        dedup_threshold: float = 1e-4,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Merge and deduplicate two Pareto-front collections.

        Points in objective space closer than `dedup_threshold` (Euclidean)
        are considered duplicates — only the first is retained.

        Returns
        -------
        merged_designs, merged_front : np.ndarray
            Sorted by J_L (ascending).
        """
        all_designs = np.vstack([designs_a, designs_b])
        all_fronts = np.vstack([front_a, front_b])

        distances = squareform(pdist(all_fronts, metric="euclidean"))
        keep = [0]
        for i in range(1, len(all_fronts)):
            if np.min(distances[i, keep]) > dedup_threshold:
                keep.append(i)

        merged_designs = all_designs[keep]
        merged_front = all_fronts[keep]

        sort_idx = np.argsort(merged_front[:, 0])
        logger.info(
            "Merged Pareto front: %d points (from %d + %d, deduplicated %d)",
            len(keep),
            len(front_a),
            len(front_b),
            len(all_fronts) - len(keep),
        )
        return merged_designs[sort_idx], merged_front[sort_idx]
