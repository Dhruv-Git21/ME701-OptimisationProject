"""
Proper Orthogonal Decomposition Reduced-Order Model (POD ROM).

Training pipeline:
  1. Mean-centre the snapshot matrix.
  2. Thin SVD → retain the leading `n_modes` spatial modes U.
  3. Fit an RBF interpolator from parameter space to each modal coefficient.

Prediction:
  1. Interpolate modal coefficients at new parameter point.
  2. Reconstruct snapshot as  s = U · a + mean.
"""
from __future__ import annotations

import logging
import numpy as np
from scipy.interpolate import RBFInterpolator

logger = logging.getLogger(__name__)


class PODROM:
    """
    POD-based surrogate for [CL, CD] prediction.

    Parameters
    ----------
    n_modes : int
        Number of POD modes to retain.
    rbf_kernel : str
        RBF kernel type (default 'thin_plate_spline').
    rbf_regularization : float
        Tikhonov regularisation for the RBF fit.
    rbf_smoothing : float
        Smoothing parameter for RBFInterpolator.
    """

    def __init__(
        self,
        n_modes: int = 10,
        rbf_kernel: str = "thin_plate_spline",
        rbf_regularization: float = 1e-3,
        rbf_smoothing: float = 0.1,
    ) -> None:
        self.n_modes = n_modes
        self.rbf_kernel = rbf_kernel
        self.rbf_regularization = rbf_regularization
        self.rbf_smoothing = rbf_smoothing

        self._mean: np.ndarray | None = None
        self._U: np.ndarray | None = None
        self._singular_values: np.ndarray | None = None
        self._rbf_interpolators: dict[int, RBFInterpolator] = {}
        self.mode_energy_cumulative: np.ndarray | None = None
        self.is_trained: bool = False

    # ------------------------------------------------------------------

    def train(self, snapshots: np.ndarray, parameters: np.ndarray) -> None:
        """
        Fit the POD ROM.

        Parameters
        ----------
        snapshots : np.ndarray, shape (N, d)
            Snapshot matrix (each row is one [CL, CD] evaluation).
        parameters : np.ndarray, shape (N, p)
            Corresponding parameter vectors [α, h, p_1, …].
        """
        logger.info(
            "Training POD ROM: %d snapshots, %d modes requested",
            snapshots.shape[0],
            self.n_modes,
        )

        self._mean = snapshots.mean(axis=0)
        centred = snapshots - self._mean

        # SVD: centred = U S Vt
        #   U   shape (N, min(N,d))  — left singular vectors (temporal)
        #   s   shape (min(N,d),)    — singular values
        #   Vt  shape (min(N,d), d)  — right singular vectors (spatial modes)
        # The spatial POD modes are the rows of Vt (columns of V = Vt.T).
        # We project onto these to get modal coefficients.
        _, s, Vt = np.linalg.svd(centred, full_matrices=False)

        # Drop modes whose singular value is < 1e-8 × max to avoid numerical blow-up
        # when d (output dimension) is small (here d=2) and one mode is near-zero.
        s_thresh = max(s[0] * 1e-8, 1e-12)
        n_valid  = int(np.sum(s > s_thresh))
        n_keep   = min(self.n_modes, n_valid, s.shape[0])
        if n_keep < self.n_modes:
            logger.info("  POD: reduced to %d non-degenerate modes (threshold %.2e)", n_keep, s_thresh)

        # Spatial modes: shape (d, n_keep)
        self._U = Vt[:n_keep].T
        self._singular_values = s[:n_keep]

        total_energy = float(np.sum(s**2))
        self.mode_energy_cumulative = np.cumsum(s**2) / total_energy * 100.0
        logger.info(
            "  POD: %d modes capture %.2f%% of snapshot energy",
            n_keep,
            self.mode_energy_cumulative[n_keep - 1],
        )

        # centred @ self._U → (N, n_keep) modal coefficients
        # suppress subnormal-float warnings from near-zero 2nd singular value
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            modal_coefficients = centred @ self._U
        modal_coefficients = np.nan_to_num(modal_coefficients, nan=0.0, posinf=0.0, neginf=0.0)

        for i in range(n_keep):
            self._rbf_interpolators[i] = RBFInterpolator(
                parameters,
                modal_coefficients[:, i],
                kernel=self.rbf_kernel,
                epsilon=1.0,
                smoothing=self.rbf_smoothing,
            )

        self.is_trained = True
        logger.info("POD ROM training complete.")

    def predict(self, parameters: np.ndarray) -> np.ndarray:
        """
        Predict snapshot values at new parameter points.

        Parameters
        ----------
        parameters : np.ndarray, shape (M, p)
            Parameter matrix.

        Returns
        -------
        predictions : np.ndarray, shape (M, d)
        """
        if not self.is_trained:
            raise RuntimeError("POD ROM has not been trained yet.")

        parameters = np.atleast_2d(parameters)
        n_keep = len(self._rbf_interpolators)

        coefficients = np.column_stack(
            [self._rbf_interpolators[i](parameters) for i in range(n_keep)]
        )  # (M, n_keep)

        return coefficients @ self._U.T + self._mean  # (M, d)

    def predict_forces(
        self, parameters: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Convenience wrapper returning (CL, CD) arrays.

        Returns
        -------
        cl, cd : np.ndarray, shape (M,) each
        """
        preds = self.predict(parameters)
        return preds[:, 0], preds[:, 1]

    def validate(
        self,
        snapshots: np.ndarray,
        parameters: np.ndarray,
    ) -> dict:
        """
        Compute relative L2 errors on a held-out validation set.

        Returns
        -------
        dict with keys: mean_error, std_error, max_error, per_output
        """
        preds = self.predict(parameters)
        norms_true = np.linalg.norm(snapshots, axis=1) + 1e-10
        errors = np.linalg.norm(preds - snapshots, axis=1) / norms_true

        # Per-output (CL, CD) absolute errors
        per_output = {
            "CL_mae": float(np.mean(np.abs(preds[:, 0] - snapshots[:, 0]))),
            "CD_mae": float(np.mean(np.abs(preds[:, 1] - snapshots[:, 1]))),
        }

        return {
            "mean_error": float(errors.mean()),
            "std_error": float(errors.std()),
            "max_error": float(errors.max()),
            "per_output": per_output,
        }
