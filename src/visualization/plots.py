"""
Publication-ready visualisation for the Pareto optimisation study.

All figures use a consistent style and are saved to the configured
results/figures directory.
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import seaborn as sns

logger = logging.getLogger(__name__)

# Consistent style across all figures
plt.rcParams.update({
    "font.family": "serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})
IIT_RED = "#8B0000"


class ParetoPlotter:
    """
    Generate all project figures and save them to `output_dir`.

    Parameters
    ----------
    output_dir : str | Path
        Directory where PNG files are written.
    dpi : int
    """

    def __init__(self, output_dir: str | Path = "results/figures", dpi: int = 300) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.dpi = dpi

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _save(self, fig: plt.Figure, name: str) -> Path:
        path = self.output_dir / name
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved figure: %s", path)
        return path

    # ------------------------------------------------------------------
    # Figure 1: Pareto front with knee-point annotations
    # ------------------------------------------------------------------

    def plot_pareto_front(
        self,
        front: np.ndarray,
        knee_indices: list[int] | None = None,
        nsga2_front: np.ndarray | None = None,
        eps_front: np.ndarray | None = None,
        title: str = "Multi-Objective Pareto Front — Ground-Effect Rear Wing",
    ) -> Path:
        """
        Plot the merged Pareto front, optionally showing the two source fronts.

        Parameters
        ----------
        front : np.ndarray, shape (N, 2)
            Merged Pareto front [J_L, J_D].
        knee_indices : list of int, optional
        nsga2_front, eps_front : np.ndarray, optional
            Source fronts to overlay.
        """
        fig, ax = plt.subplots(figsize=(12, 8))

        cl = -front[:, 0]
        cd = front[:, 1]
        sort_idx = np.argsort(cl)

        if nsga2_front is not None:
            ax.scatter(
                -nsga2_front[:, 0], nsga2_front[:, 1],
                c="steelblue", alpha=0.4, s=30, label="NSGA-II points", zorder=2,
            )
        if eps_front is not None:
            ax.scatter(
                -eps_front[:, 0], eps_front[:, 1],
                c="darkorange", alpha=0.4, s=30, marker="^", label="ε-Constraint points", zorder=2,
            )

        ax.plot(
            cl[sort_idx], cd[sort_idx],
            color=IIT_RED, linewidth=2.5, zorder=3,
            label=f"Pareto front ({len(front)} points)",
        )
        ax.scatter(cl[sort_idx], cd[sort_idx], color=IIT_RED, s=50, zorder=4)

        if knee_indices:
            knee_cl = [-front[i, 0] for i in knee_indices]
            knee_cd = [front[i, 1] for i in knee_indices]
            ax.scatter(
                knee_cl, knee_cd,
                color="gold", edgecolors="black", s=200, zorder=5,
                marker="*", label="Knee points",
            )

        ax.set_xlabel("$C_L$ (lift coefficient)", fontsize=13)
        ax.set_ylabel("$C_D$ (drag coefficient)", fontsize=13)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.legend(fontsize=11)
        ax.set_facecolor("#f9f9f9")

        return self._save(fig, "pareto_front.png")

    # ------------------------------------------------------------------
    # Figure 2: Design-variable evolution along the Pareto front
    # ------------------------------------------------------------------

    def plot_design_evolution(
        self,
        designs: np.ndarray,
        front: np.ndarray,
    ) -> Path:
        """
        Show how each Bezier control point varies along the Pareto front.
        The front is sorted by CL (ascending) before plotting.
        """
        sort_idx = np.argsort(-front[:, 0])   # ascending CL
        sorted_designs = designs[sort_idx]
        n_cp = designs.shape[1]

        fig, axes = plt.subplots(n_cp, 1, figsize=(12, 3 * n_cp), sharex=True)
        if n_cp == 1:
            axes = [axes]

        x_axis = np.arange(len(sorted_designs))
        colors = sns.color_palette("husl", n_cp)

        for i, ax in enumerate(axes):
            ax.plot(x_axis, sorted_designs[:, i], color=colors[i],
                    linewidth=2.0, marker="o", markersize=5)
            ax.set_ylabel(f"$p_{{{i+1}}}$", fontsize=12)
            ax.set_facecolor("#f9f9f9")

        axes[-1].set_xlabel("Pareto point index (sorted by $C_L$↑)", fontsize=12)
        fig.suptitle(
            "Bezier Control-Point Evolution Along the Pareto Front",
            fontsize=13, fontweight="bold",
        )
        plt.tight_layout()
        return self._save(fig, "design_evolution.png")

    # ------------------------------------------------------------------
    # Figure 3: Trade-off rate along the front
    # ------------------------------------------------------------------

    def plot_trade_off_rates(self, trade_off_rates: np.ndarray) -> Path:
        """Plot local dJ_D/dJ_L along the Pareto front."""
        fig, ax = plt.subplots(figsize=(12, 6))

        finite_mask = np.isfinite(trade_off_rates)
        clipped = np.clip(
            trade_off_rates,
            np.nanpercentile(trade_off_rates[finite_mask], 5),
            np.nanpercentile(trade_off_rates[finite_mask], 95),
        )

        ax.plot(
            np.arange(len(clipped)), clipped,
            color="darkorange", linewidth=2.5, marker="o", markersize=6,
        )
        ax.axhline(0, color="gray", linewidth=1.0, linestyle=":")
        ax.set_xlabel("Front progression (index)", fontsize=12)
        ax.set_ylabel(r"$\mathrm{d}J_D / \mathrm{d}J_L$", fontsize=12)
        ax.set_title(
            "Local Trade-off Rate: Drag Cost per Unit Lift Gain",
            fontsize=13, fontweight="bold",
        )
        ax.set_facecolor("#f9f9f9")

        return self._save(fig, "trade_off_rates.png")

    # ------------------------------------------------------------------
    # Figure 4: POD mode energy spectrum
    # ------------------------------------------------------------------

    def plot_pod_energy(self, cumulative_energy: np.ndarray) -> Path:
        """Bar + cumulative line chart of POD mode energy."""
        n = len(cumulative_energy)
        individual = np.diff(np.concatenate([[0.0], cumulative_energy]))

        fig, ax1 = plt.subplots(figsize=(10, 5))
        ax2 = ax1.twinx()

        ax1.bar(np.arange(1, n + 1), individual, color=IIT_RED, alpha=0.7, label="Mode energy")
        ax2.plot(np.arange(1, n + 1), cumulative_energy, "k-o", linewidth=2, label="Cumulative %")
        ax2.axhline(99.0, linestyle="--", color="gray", linewidth=1)
        ax2.text(n * 0.7, 99.5, "99%", color="gray", fontsize=10)

        ax1.set_xlabel("POD mode", fontsize=12)
        ax1.set_ylabel("Individual mode energy (%)", fontsize=12)
        ax2.set_ylabel("Cumulative energy (%)", fontsize=12)
        ax1.set_title("POD Mode Energy Spectrum", fontsize=13, fontweight="bold")

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=10)

        return self._save(fig, "pod_energy_spectrum.png")

    # ------------------------------------------------------------------
    # Figure 5: Summary dashboard (2×2 grid)
    # ------------------------------------------------------------------

    def plot_dashboard(
        self,
        front: np.ndarray,
        designs: np.ndarray,
        trade_off_rates: np.ndarray,
        pod_energy: np.ndarray,
        knee_indices: list[int] | None = None,
    ) -> Path:
        """Compact 2×2 dashboard combining the four main plots."""
        fig = plt.figure(figsize=(16, 12))
        gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.35)

        cl = -front[:, 0]
        cd = front[:, 1]
        sort_idx = np.argsort(cl)

        # ── Top-left: Pareto front ──────────────────────────────────────
        ax0 = fig.add_subplot(gs[0, 0])
        ax0.plot(cl[sort_idx], cd[sort_idx], color=IIT_RED, linewidth=2, marker="o", markersize=5)
        if knee_indices:
            ax0.scatter(
                [-front[i, 0] for i in knee_indices],
                [front[i, 1] for i in knee_indices],
                color="gold", edgecolors="black", s=150, zorder=5, marker="*",
            )
        ax0.set_xlabel("$C_L$"); ax0.set_ylabel("$C_D$")
        ax0.set_title("Pareto Front", fontweight="bold")
        ax0.set_facecolor("#f9f9f9")

        # ── Top-right: L/D ratio along front ───────────────────────────
        ax1 = fig.add_subplot(gs[0, 1])
        ld = cl / (cd + 1e-10)
        ax1.plot(np.arange(len(cl[sort_idx])), ld[sort_idx], color="steelblue", linewidth=2, marker="o", markersize=5)
        ax1.set_xlabel("Pareto index"); ax1.set_ylabel("$C_L / C_D$")
        ax1.set_title("Lift-to-Drag Ratio", fontweight="bold")
        ax1.set_facecolor("#f9f9f9")

        # ── Bottom-left: trade-off rates ────────────────────────────────
        ax2 = fig.add_subplot(gs[1, 0])
        finite = np.isfinite(trade_off_rates)
        clipped = np.clip(
            trade_off_rates,
            np.nanpercentile(trade_off_rates[finite], 5),
            np.nanpercentile(trade_off_rates[finite], 95),
        )
        ax2.plot(clipped, color="darkorange", linewidth=2, marker="o", markersize=5)
        ax2.axhline(0, color="gray", linewidth=1, linestyle=":")
        ax2.set_xlabel("Front index"); ax2.set_ylabel(r"$\mathrm{d}J_D/\mathrm{d}J_L$")
        ax2.set_title("Trade-off Rate", fontweight="bold")
        ax2.set_facecolor("#f9f9f9")

        # ── Bottom-right: POD energy ─────────────────────────────────
        ax3 = fig.add_subplot(gs[1, 1])
        n = len(pod_energy)
        individual = np.diff(np.concatenate([[0.0], pod_energy]))
        ax3.bar(np.arange(1, n + 1), individual, color=IIT_RED, alpha=0.7)
        ax3b = ax3.twinx()
        ax3b.plot(np.arange(1, n + 1), pod_energy, "k-o", linewidth=1.5)
        ax3.set_xlabel("POD mode"); ax3.set_ylabel("Mode energy (%)")
        ax3b.set_ylabel("Cumulative (%)")
        ax3.set_title("POD Energy Spectrum", fontweight="bold")

        fig.suptitle(
            "Multi-Objective Optimisation of a Ground-Effect Rear Wing\n"
            "IIT Bombay ME701 — Dhruv Goyal & Dev Suthar",
            fontsize=14, fontweight="bold",
        )

        return self._save(fig, "dashboard.png")
