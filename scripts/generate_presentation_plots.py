"""
Generate all presentation-quality figures from saved optimisation results.

Loads results/data/optimization_results.json and results/data/snapshots.npz,
then produces a suite of publication-ready figures covering:

  1.  pareto_front_fixed.png          — Normalised Pareto front (CL vs CD)
  2.  tradeoff_curve.png              — Simple trade-off curve with annotations
  3.  camber_shapes.png               — γ(x) profiles for 5 selected designs
  4.  aero_polar.png                  — CL–CD polar (α-sweep) for 3 designs
  5.  ground_effect.png               — CL & CD vs ride height h
  6.  cl_cd_vs_alpha.png              — CL and CD vs α for 3 key designs
  7.  envelope_weight.png             — Operating-envelope weight function w(v)
  8.  rom_validation.png              — ROM predicted vs actual CL and CD
  9.  ld_along_front.png              — L/D ratio along the Pareto front
  10. sensitivity_heatmap.png         — Control-point sensitivity to each objective

Usage
-----
    python scripts/generate_presentation_plots.py [--config config/config.yaml]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import numpy as np
import yaml
from scipy.integrate import quad

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.aerodynamics import ThinAirfoilModel
from src.geometry import DesignSpace
from src.rom import PODROM

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)

# ── Style ──────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 150,
})

IIT_RED    = "#8B0000"
STEEL_BLUE = "#2E6FAE"
ORANGE     = "#E07B00"
GREEN      = "#2E8B57"
PURPLE     = "#6B3FA0"
GOLD       = "#D4AC0D"

DPI = 300


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def save(fig: plt.Figure, name: str, out_dir: Path) -> None:
    path = out_dir / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved: %s", path)


def compute_w_eff(v_min: float, v_max: float, cfg: dict) -> float:
    """Effective velocity-weight integral ∫w(v)dv over [v_min, v_max]."""
    env = cfg["operating_envelope"]
    centers = np.array([env["urban_center"], env["highway_center"], env["track_center"]])
    weights = np.array([env["urban_weight"], env["highway_weight"], env["track_weight"]])
    sig2 = float(env["gaussian_width"])

    def w(v):
        return float(np.dot(weights, np.exp(-((v - centers) ** 2) / sig2)))

    result, _ = quad(w, v_min, v_max)
    return result


def normalise_front(front: np.ndarray, w_eff: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (effective_CL, effective_CD) from raw objective array."""
    eff_cl = -front[:, 0] / w_eff   # J_L = -∫w·CL dv → CL_eff = -J_L / W
    eff_cd = front[:, 1] / w_eff    # J_D =  ∫w·CD dv → CD_eff =  J_D / W
    return eff_cl, eff_cd


def pareto_sort(front_raw: np.ndarray) -> np.ndarray:
    """Return indices that sort by J_L ascending (CL ascending)."""
    return np.argsort(front_raw[:, 0])


# ═══════════════════════════════════════════════════════════════════════════════
# Plot 1: Fixed Pareto Front
# ═══════════════════════════════════════════════════════════════════════════════

def _halo_scatter(ax, x, y, color, marker, size, edge_color, edge_width,
                  zorder, label=None, alpha=1.0):
    """
    Draw a marker with a thick white halo ring so it pops off any background.
    Two scatter calls: white ring first, then coloured marker on top.
    """
    # White halo (slightly larger, pure white edge)
    ax.scatter(x, y, color="white", s=size * 2.2, marker=marker,
               edgecolors="white", linewidths=edge_width + 2,
               zorder=zorder - 1, alpha=1.0)
    # Coloured marker
    kw = dict(color=color, s=size, marker=marker,
              edgecolors=edge_color, linewidths=edge_width,
              zorder=zorder, alpha=alpha)
    if label:
        kw["label"] = label
    ax.scatter(x, y, **kw)


def plot_pareto_front_fixed(
    merged_front: np.ndarray,
    nsga2_front: np.ndarray,
    eps_front: np.ndarray,
    w_eff: float,
    out_dir: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 8))

    # Normalise all fronts
    cl_m, cd_m = normalise_front(merged_front, w_eff)
    cl_n, cd_n = normalise_front(nsga2_front, w_eff)

    # ── Layer 1: NSGA-II source points (bottom) ─────────────────────
    ax.scatter(cl_n, cd_n, color=STEEL_BLUE, s=60, alpha=0.55, zorder=3,
               edgecolors="white", linewidths=0.5,
               label=f"NSGA-II ({len(cl_n)} pts)")

    # ── Layer 2: Pareto curve ────────────────────────────────────────
    si = np.argsort(cl_m)
    ax.plot(cl_m[si], cd_m[si], color=IIT_RED, linewidth=2.2, zorder=4,
            label="Pareto front")

    # ── Layer 3: ε-Constraint points ────────────────────────────────
    # Check whether any ε-constraint point is visually distinct from the
    # nearest NSGA-II point in normalised (CL, CD) space.
    # Normalisation scale = axis variation so the threshold is pixel-aware.
    eps_note_text = None
    if eps_front is not None and len(eps_front) > 0:
        cl_e, cd_e = normalise_front(eps_front, w_eff)

        cl_scale = max(cl_m.max() - cl_m.min(), 1e-10)
        cd_scale = max(cd_m.max() - cd_m.min(), 1e-10)

        # Euclidean distance in normalised space for each ε point to its
        # nearest NSGA-II neighbour
        min_dists = np.array([
            np.min(np.hypot(
                (cl_e[i] - cl_n) / cl_scale,
                (cd_e[i] - cd_n) / cd_scale,
            ))
            for i in range(len(cl_e))
        ])

        # A point is "visible" if it is more than 2% of the axis range
        # away from every NSGA-II point
        VISIBILITY_THRESH = 0.02
        visible_mask = min_dists > VISIBILITY_THRESH
        n_visible = visible_mask.sum()

        if n_visible > 0:
            # Draw only the truly distinct ε-constraint points
            cl_ev, cd_ev = cl_e[visible_mask], cd_e[visible_mask]
            ax.scatter(cl_ev, cd_ev, color="white", s=520, marker="^",
                       edgecolors="white", linewidths=3, zorder=7, alpha=1.0)
            ax.scatter(cl_ev, cd_ev, color=ORANGE, s=260, marker="^",
                       edgecolors="#333333", linewidths=1.5, zorder=8,
                       alpha=1.0,
                       label=f"ε-Constraint ({n_visible} unique pts)")
        else:
            # All ε-constraint points overlap with NSGA-II — omit from legend
            # and show an explanatory note instead
            eps_note_text = (
                f"ε-Constraint: {len(cl_e)} pts computed\n"
                "→ all coincide with NSGA-II front\n"
                "(NSGA-II coverage was complete)"
            )

    # ── Layer 4: Knee points ─────────────────────────────────────────
    f_norm = np.column_stack([cl_m, cd_m])
    f_norm = f_norm - f_norm.min(axis=0)
    span   = f_norm.max(axis=0) + 1e-10
    f_norm = f_norm / span
    start, end = f_norm[0], f_norm[-1]
    lv = end - start
    lu = lv / (np.linalg.norm(lv) + 1e-10)
    dists = np.array([
        np.linalg.norm((f_norm[i] - start) - np.dot(f_norm[i] - start, lu) * lu)
        for i in range(len(f_norm))
    ])
    thresh   = np.percentile(dists, 94)
    knee_idx = np.where(dists >= thresh)[0]

    _halo_scatter(ax, cl_m[knee_idx], cd_m[knee_idx],
                  color="#CC0000", marker="o", size=220,
                  edge_color="black", edge_width=1.5,
                  zorder=9, label=f"Knee pts ({len(knee_idx)})", alpha=0.95)

    # ── Layer 5: Special design points — largest, topmost ────────────
    best_ld_idx = np.argmax(cl_m / (cd_m + 1e-10))
    min_cd_idx  = np.argmin(cd_m)
    max_cl_idx  = np.argmax(cl_m)

    # When best-L/D and max-CL coincide at the same design, show a combined
    # annotation rather than two overlapping arrows.
    ld_same_as_max_cl = (best_ld_idx == max_cl_idx)

    if ld_same_as_max_cl:
        # Draw both markers stacked at the same point
        _halo_scatter(ax, cl_m[max_cl_idx], cd_m[max_cl_idx],
                      color=PURPLE, marker="s", size=280,
                      edge_color="black", edge_width=1.8, zorder=10,
                      label="Max $C_L$")
        _halo_scatter(ax, cl_m[best_ld_idx], cd_m[best_ld_idx],
                      color=GOLD, marker="*", size=600,
                      edge_color="black", edge_width=2.0, zorder=11,
                      label="Best L/D")
        # Single combined annotation above-right, clear of the inset
        ax.annotate(
            "Max $C_L$\n& Best L/D",
            xy=(cl_m[max_cl_idx], cd_m[max_cl_idx]),
            xycoords="data",
            xytext=(0.80, 0.88),
            textcoords="axes fraction",
            fontsize=10, color=PURPLE, fontweight="bold",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=PURPLE,
                      linewidth=2.0, alpha=0.96),
            arrowprops=dict(arrowstyle="-|>", color=PURPLE, lw=1.8,
                            connectionstyle="arc3,rad=0.20"),
        )
        # Additional small "Best L/D" text tag below the combined label
        ax.annotate(
            f"L/D = {(cl_m[best_ld_idx]/(cd_m[best_ld_idx]+1e-10)):.2f}",
            xy=(cl_m[best_ld_idx], cd_m[best_ld_idx]),
            xycoords="data",
            xytext=(0.80, 0.75),
            textcoords="axes fraction",
            fontsize=9, color=GOLD, fontweight="bold",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GOLD,
                      linewidth=1.8, alpha=0.96),
            arrowprops=dict(arrowstyle="-|>", color=GOLD, lw=1.5,
                            connectionstyle="arc3,rad=-0.15"),
        )
    else:
        # Distinct designs — annotate separately
        for lab, idx, col, mrk, sz, ew, axes_xy, arc in [
            ("Best L/D",  best_ld_idx, GOLD,   "*", 600, 2.0, (0.78, 0.22), -0.30),
            ("Max $C_L$", max_cl_idx,  PURPLE, "s", 280, 1.8, (0.82, 0.88),  0.25),
        ]:
            _halo_scatter(ax, cl_m[idx], cd_m[idx],
                          color=col, marker=mrk, size=sz,
                          edge_color="black", edge_width=ew,
                          zorder=10, label=lab)
            ax.annotate(
                lab,
                xy=(cl_m[idx], cd_m[idx]),
                xycoords="data", xytext=axes_xy,
                textcoords="axes fraction",
                fontsize=10, color=col, fontweight="bold",
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=col,
                          linewidth=2.0, alpha=0.96),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=1.8,
                                connectionstyle=f"arc3,rad={arc}"),
            )

    # Min CD is always separate
    _halo_scatter(ax, cl_m[min_cd_idx], cd_m[min_cd_idx],
                  color=GREEN, marker="D", size=280,
                  edge_color="black", edge_width=1.8, zorder=10,
                  label="Min $C_D$")
    ax.annotate(
        "Min $C_D$",
        xy=(cl_m[min_cd_idx], cd_m[min_cd_idx]),
        xycoords="data", xytext=(0.13, 0.20),
        textcoords="axes fraction",
        fontsize=10, color=GREEN, fontweight="bold",
        ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GREEN,
                  linewidth=2.0, alpha=0.96),
        arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.8,
                        connectionstyle="arc3,rad=0.30"),
    )

    # ── Axes & limits ────────────────────────────────────────────────
    ax.set_xlabel(r"Envelope-averaged $C_L$  $\left(\frac{-J_L}{W_{\mathrm{eff}}}\right)$",
                  fontsize=13)
    ax.set_ylabel(r"Envelope-averaged $C_D$  $\left(\frac{J_D}{W_{\mathrm{eff}}}\right)$",
                  fontsize=13)
    ax.set_title(
        "Pareto-Optimal Trade-off: Ground-Effect Rear Wing\n"
        r"Envelope-weighted objectives · $W_{\mathrm{eff}}$ = " + f"{w_eff:.2f} m/s",
        fontsize=14, fontweight="bold",
    )

    cl_pad = (cl_m.max() - cl_m.min()) * 0.45 + 1e-4
    cd_pad = (cd_m.max() - cd_m.min()) * 0.45 + 1e-4
    ax.set_xlim(cl_m.min() - cl_pad, cl_m.max() + cl_pad)
    ax.set_ylim(cd_m.min() - cd_pad, cd_m.max() + cd_pad)

    # Legend
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, fontsize=10.5, loc="upper left",
              framealpha=0.95, edgecolor="#cccccc",
              handlelength=1.8, handleheight=1.8, borderpad=0.8)
    ax.set_facecolor("#f9f9f9")

    # ε-Constraint explanation note (shown when all pts overlap with NSGA-II)
    if eps_note_text is not None:
        ax.text(
            0.015, 0.57, eps_note_text,
            transform=ax.transAxes,
            fontsize=8.5, color="#884400",
            va="top", ha="left",
            style="italic",
            bbox=dict(boxstyle="round,pad=0.4", fc="#FFF8E7",
                      ec=ORANGE, linewidth=1.4, alpha=0.93),
        )

    # ── Inset: full-scale context ────────────────────────────────────
    ins = ax.inset_axes([0.62, 0.06, 0.35, 0.32])
    ins.plot(cl_m[si], cd_m[si], color=IIT_RED, linewidth=1.8)
    ins.scatter(cl_m, cd_m, color=STEEL_BLUE, s=10, alpha=0.45)
    # In the inset always show ε-constraint triangles (overlap is less
    # problematic at small scale and confirms they were computed)
    if eps_front is not None and len(eps_front) > 0:
        ins.scatter(cl_e, cd_e, color=ORANGE, s=30, marker="^",
                    edgecolors="#333333", linewidths=0.8, zorder=5)
    ins.scatter(cl_m[knee_idx], cd_m[knee_idx], color="#CC0000",
                s=40, marker="o", edgecolors="black", linewidths=0.6, zorder=6)
    ins.scatter(cl_m[best_ld_idx], cd_m[best_ld_idx],
                color=GOLD, s=100, marker="*", edgecolors="black", linewidths=0.6, zorder=7)
    ins.set_xlabel("$C_L$", fontsize=8)
    ins.set_ylabel("$C_D$", fontsize=8)
    ins.set_title("Full scale", fontsize=8)
    ins.tick_params(labelsize=7)
    ins.set_facecolor("#efefef")

    save(fig, "pareto_front_fixed.png", out_dir)


# ═══════════════════════════════════════════════════════════════════════════════
# Plot 2: Simple Trade-off Curve
# ═══════════════════════════════════════════════════════════════════════════════

def plot_tradeoff_curve(
    merged_front: np.ndarray,
    w_eff: float,
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    cl_m, cd_m = normalise_front(merged_front, w_eff)
    si = np.argsort(cl_m)
    cl_s = cl_m[si]
    cd_s = cd_m[si]

    # ── Left: CL vs CD trade-off ─────────────────────────────────────
    ax = axes[0]
    ax.plot(cl_s, cd_s, color=IIT_RED, linewidth=3.0, solid_capstyle="round",
            label="Pareto front")
    ax.fill_between(cl_s, cd_s, cd_s.min(), alpha=0.10, color=IIT_RED,
                    label="Feasible but suboptimal")

    # Direction arrows
    for i in range(5, len(cl_s) - 5, 12):
        dx = cl_s[i+1] - cl_s[i-1]
        dy = cd_s[i+1] - cd_s[i-1]
        ax.annotate("", xy=(cl_s[i] + dx*0.3, cd_s[i] + dy*0.3),
                    xytext=(cl_s[i], cd_s[i]),
                    arrowprops=dict(arrowstyle="->", color=IIT_RED, lw=1.5))

    # Regime annotations
    ql = np.percentile(cl_s, 20)
    qm = np.percentile(cl_s, 50)
    qh = np.percentile(cl_s, 80)
    ql_cd = np.interp(ql, cl_s, cd_s)
    qm_cd = np.interp(qm, cl_s, cd_s)
    qh_cd = np.interp(qh, cl_s, cd_s)

    for (cx, cy, label, col) in [
        (ql, ql_cd, "Efficiency\nregion", GREEN),
        (qm, qm_cd, "Balanced\ndesign", STEEL_BLUE),
        (qh, qh_cd, "High\ndownforce", ORANGE),
    ]:
        ax.annotate(label, xy=(cx, cy), xytext=(cx, cy + (cd_s.max()-cd_s.min())*0.6),
                    fontsize=9, color=col, ha="center",
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2),
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7))

    ax.set_xlabel(r"Envelope-averaged $C_L$ (downforce)", fontsize=12)
    ax.set_ylabel(r"Envelope-averaged $C_D$ (drag)", fontsize=12)
    ax.set_title("Pareto Trade-off Curve\nMore Downforce → More Drag", fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_facecolor("#f9f9f9")

    # ── Right: L/D ratio along the front ─────────────────────────────
    ax2 = axes[1]
    ld = cl_s / (cd_s + 1e-10)
    x_idx = np.arange(len(cl_s))

    ax2.plot(x_idx, ld, color=STEEL_BLUE, linewidth=2.5, label="$C_L/C_D$")
    ax2.fill_between(x_idx, ld, ld.min(), alpha=0.15, color=STEEL_BLUE)

    best_ld_i = np.argmax(ld)
    ax2.scatter(best_ld_i, ld[best_ld_i], color=GOLD, s=200, zorder=5,
                marker="*", edgecolors="black", linewidths=0.8,
                label=f"Best $L/D$ = {ld[best_ld_i]:.2f}")
    ax2.axvline(best_ld_i, color=GOLD, linestyle="--", linewidth=1.2, alpha=0.6)

    # Shade efficiency vs downforce zones
    ax2.axvspan(0, best_ld_i, alpha=0.07, color=GREEN, label="Efficiency zone")
    ax2.axvspan(best_ld_i, len(cl_s)-1, alpha=0.07, color=ORANGE, label="Downforce zone")

    ax2.set_xlabel("Pareto index  (→ increasing $C_L$)", fontsize=12)
    ax2.set_ylabel("Lift-to-Drag Ratio  $C_L/C_D$", fontsize=12)
    ax2.set_title("Aerodynamic Efficiency Along Pareto Front", fontsize=12, fontweight="bold")
    ax2.legend(fontsize=10)
    ax2.set_facecolor("#f9f9f9")

    fig.suptitle(
        "Downforce–Drag Trade-off Landscape — Ground-Effect Rear Wing",
        fontsize=14, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    save(fig, "tradeoff_curve.png", out_dir)


# ═══════════════════════════════════════════════════════════════════════════════
# Plot 3: Camber-line shapes for selected designs
# ═══════════════════════════════════════════════════════════════════════════════

def plot_camber_shapes(
    merged_front: np.ndarray,
    merged_designs: np.ndarray,
    design_space: DesignSpace,
    w_eff: float,
    out_dir: Path,
) -> None:
    cl_m, cd_m = normalise_front(merged_front, w_eff)
    si = np.argsort(cl_m)
    cl_s = cl_m[si]
    designs_s = merged_designs[si]

    # Pick 5 designs evenly spaced along the front
    n_pick = 5
    pick_idx = np.round(np.linspace(0, len(cl_s) - 1, n_pick)).astype(int)
    colors = [GREEN, STEEL_BLUE, PURPLE, ORANGE, IIT_RED]
    labels = ["Min drag", "Low drag", "Balanced", "High lift", "Max lift"]

    fig, axes = plt.subplots(2, 1, figsize=(12, 9), gridspec_kw={"height_ratios": [3, 1]})

    x = design_space.x_stations
    ax = axes[0]

    for rank, (pi, col, lab) in enumerate(zip(pick_idx, colors, labels)):
        gamma = design_space.camber_from_control_points(designs_s[pi])
        cl_val = cl_s[pi]
        cd_val = cd_m[si][pi]
        ax.plot(x, gamma * 100, color=col, linewidth=2.5,
                label=f"{lab}:  $C_L$={cl_val:.4f},  $C_D$={cd_val:.5f}")

    ax.axhline(0, color="gray", linewidth=1.0, linestyle=":")
    ax.fill_between(x, 0, 0, alpha=0)     # just for spacing
    ax.set_xlabel("Chord position $x/c$", fontsize=12)
    ax.set_ylabel(r"Camber $\gamma(x)$  ×100 (%c)", fontsize=12)
    ax.set_title(
        "Camber-Line Profiles for Selected Pareto Designs\n"
        "5 designs sampled evenly along the Pareto front",
        fontsize=12, fontweight="bold",
    )
    ax.legend(fontsize=10, loc="upper left")
    ax.set_facecolor("#f9f9f9")

    # Lower panel: Pareto front with selected designs highlighted
    ax2 = axes[1]
    ax2.plot(cl_s, cd_m[si], color="lightgray", linewidth=2)
    for pi, col, lab in zip(pick_idx, colors, labels):
        ax2.scatter(cl_s[pi], cd_m[si][pi], color=col, s=100, zorder=4,
                    edgecolors="black", linewidths=0.7)
    ax2.set_xlabel(r"$C_L$ (effective)", fontsize=11)
    ax2.set_ylabel(r"$C_D$ (effective)", fontsize=11)
    ax2.set_title("Position on Pareto Front", fontsize=10)
    ax2.set_facecolor("#f9f9f9")

    plt.tight_layout()
    save(fig, "camber_shapes.png", out_dir)


# ═══════════════════════════════════════════════════════════════════════════════
# Plot 4: Aerodynamic Polar (α-sweep) for 3 key designs
# ═══════════════════════════════════════════════════════════════════════════════

def plot_aero_polar(
    merged_front: np.ndarray,
    merged_designs: np.ndarray,
    design_space: DesignSpace,
    aero_model: ThinAirfoilModel,
    w_eff: float,
    out_dir: Path,
) -> None:
    cl_m, cd_m = normalise_front(merged_front, w_eff)
    si = np.argsort(cl_m)
    cl_s, cd_s = cl_m[si], cd_m[si]
    designs_s = merged_designs[si]

    # 3 key designs: min-CD, best-L/D, max-CL
    idx_min_cd  = np.argmin(cd_s)
    idx_best_ld = np.argmax(cl_s / (cd_s + 1e-10))
    idx_max_cl  = np.argmax(cl_s)

    design_set = [
        (idx_min_cd,  GREEN,      "Min drag design"),
        (idx_best_ld, STEEL_BLUE, "Best $L/D$ design"),
        (idx_max_cl,  IIT_RED,    "Max downforce design"),
    ]

    alphas = np.linspace(-5, 25, 120)
    h_nom  = float(design_space.h_min + design_space.h_max) / 2
    v_nom  = 30.0

    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    ax_polar, ax_cl, ax_cd = axes

    for d_idx, col, lab in design_set:
        cp   = designs_s[d_idx]
        gamma = design_space.camber_from_control_points(cp)

        cl_arr = np.array([aero_model.compute_forces(a, gamma, h_nom, v_nom)[0] for a in alphas])
        cd_arr = np.array([aero_model.compute_forces(a, gamma, h_nom, v_nom)[1] for a in alphas])

        ax_polar.plot(cd_arr, cl_arr, color=col, linewidth=2.2, label=lab)
        ax_cl.plot(alphas, cl_arr, color=col, linewidth=2.2, label=lab)
        ax_cd.plot(alphas, cd_arr, color=col, linewidth=2.2, label=lab)

        # Mark operating point (α=15°)
        cl15 = aero_model.compute_forces(15.0, gamma, h_nom, v_nom)[0]
        cd15 = aero_model.compute_forces(15.0, gamma, h_nom, v_nom)[1]
        ax_polar.scatter(cd15, cl15, color=col, s=90, zorder=5,
                         edgecolors="black", linewidths=0.8)
        ax_cl.scatter(15.0, cl15, color=col, s=90, zorder=5,
                      edgecolors="black", linewidths=0.8)
        ax_cd.scatter(15.0, cd15, color=col, s=90, zorder=5,
                      edgecolors="black", linewidths=0.8)

    ax_polar.set_xlabel("$C_D$", fontsize=12); ax_polar.set_ylabel("$C_L$", fontsize=12)
    ax_polar.set_title("Aerodynamic Polar\n($C_L$ vs $C_D$, α sweep)", fontsize=11, fontweight="bold")
    ax_polar.legend(fontsize=9); ax_polar.set_facecolor("#f9f9f9")

    ax_cl.set_xlabel("Angle of Attack α (°)", fontsize=12); ax_cl.set_ylabel("$C_L$", fontsize=12)
    ax_cl.set_title("Lift Curve\n($C_L$ vs α)", fontsize=11, fontweight="bold")
    ax_cl.axvline(15, color="gray", linestyle="--", linewidth=1, label="α = 15° (nominal)")
    ax_cl.legend(fontsize=9); ax_cl.set_facecolor("#f9f9f9")

    ax_cd.set_xlabel("Angle of Attack α (°)", fontsize=12); ax_cd.set_ylabel("$C_D$", fontsize=12)
    ax_cd.set_title("Drag Polar\n($C_D$ vs α)", fontsize=11, fontweight="bold")
    ax_cd.axvline(15, color="gray", linestyle="--", linewidth=1, label="α = 15° (nominal)")
    ax_cd.legend(fontsize=9); ax_cd.set_facecolor("#f9f9f9")

    fig.suptitle(
        "Aerodynamic Characteristics — 3 Key Pareto Designs\n"
        f"Operating point marker: α=15°, h={h_nom:.0f} mm",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    save(fig, "aero_polar.png", out_dir)


# ═══════════════════════════════════════════════════════════════════════════════
# Plot 5: Ground effect — CL and CD vs ride height
# ═══════════════════════════════════════════════════════════════════════════════

def plot_ground_effect(
    merged_front: np.ndarray,
    merged_designs: np.ndarray,
    design_space: DesignSpace,
    aero_model: ThinAirfoilModel,
    w_eff: float,
    out_dir: Path,
) -> None:
    cl_m, cd_m = normalise_front(merged_front, w_eff)
    si = np.argsort(cl_m)
    designs_s = merged_designs[si]

    idx_best_ld = np.argmax(cl_m[si] / (cd_m[si] + 1e-10))
    cp    = designs_s[idx_best_ld]
    gamma = design_space.camber_from_control_points(cp)

    heights = np.linspace(design_space.h_min, design_space.h_max + 200, 200)
    alphas_show = [5, 10, 15, 20]
    colors_alpha = [GREEN, STEEL_BLUE, ORANGE, IIT_RED]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    ax_cl, ax_cd, ax_ld = axes

    for alpha, col in zip(alphas_show, colors_alpha):
        cl_h = np.array([aero_model.compute_forces(alpha, gamma, h, 30.0)[0] for h in heights])
        cd_h = np.array([aero_model.compute_forces(alpha, gamma, h, 30.0)[1] for h in heights])

        ax_cl.plot(heights, cl_h, color=col, linewidth=2.2, label=f"α = {alpha}°")
        ax_cd.plot(heights, cd_h, color=col, linewidth=2.2, label=f"α = {alpha}°")
        ax_ld.plot(heights, cl_h / (cd_h + 1e-10), color=col, linewidth=2.2, label=f"α = {alpha}°")

    for ax in axes:
        ax.axvspan(design_space.h_min, design_space.h_max,
                   alpha=0.08, color=IIT_RED, label="Design h range")
        ax.set_xlabel("Ride height $h$ (mm)", fontsize=12)
        ax.set_facecolor("#f9f9f9")
        ax.legend(fontsize=9)

    ax_cl.set_ylabel("$C_L$", fontsize=12)
    ax_cl.set_title("Lift vs Ride Height\n(Ground Effect)", fontsize=11, fontweight="bold")
    ax_cd.set_ylabel("$C_D$", fontsize=12)
    ax_cd.set_title("Drag vs Ride Height\n(Induced Drag Correction)", fontsize=11, fontweight="bold")
    ax_ld.set_ylabel("$C_L / C_D$", fontsize=12)
    ax_ld.set_title("Aerodynamic Efficiency\nvs Ride Height", fontsize=11, fontweight="bold")

    fig.suptitle(
        "Ground Effect Characterisation — Best L/D Pareto Design",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    save(fig, "ground_effect.png", out_dir)


# ═══════════════════════════════════════════════════════════════════════════════
# Plot 6: CL and CD vs α for 3 key designs (standalone)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_cl_cd_vs_alpha(
    merged_front: np.ndarray,
    merged_designs: np.ndarray,
    design_space: DesignSpace,
    aero_model: ThinAirfoilModel,
    w_eff: float,
    out_dir: Path,
) -> None:
    cl_m, cd_m = normalise_front(merged_front, w_eff)
    si = np.argsort(cl_m)
    cl_s, cd_s = cl_m[si], cd_m[si]
    designs_s = merged_designs[si]

    idx_min_cd  = np.argmin(cd_s)
    idx_best_ld = np.argmax(cl_s / (cd_s + 1e-10))
    idx_max_cl  = np.argmax(cl_s)

    design_set = [
        (idx_min_cd,  GREEN,      "Min drag"),
        (idx_best_ld, STEEL_BLUE, "Best $L/D$"),
        (idx_max_cl,  IIT_RED,    "Max $C_L$"),
    ]

    alphas = np.linspace(-3, 22, 100)
    h_nom  = (design_space.h_min + design_space.h_max) / 2.0
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for d_idx, col, lab in design_set:
        cp    = designs_s[d_idx]
        gamma = design_space.camber_from_control_points(cp)
        cl_arr = [aero_model.compute_forces(a, gamma, h_nom, 30.0)[0] for a in alphas]
        cd_arr = [aero_model.compute_forces(a, gamma, h_nom, 30.0)[1] for a in alphas]

        axes[0].plot(alphas, cl_arr, color=col, linewidth=2.3, label=lab)
        axes[1].plot(alphas, cd_arr, color=col, linewidth=2.3, label=lab)

    for ax, (ylabel, title) in zip(
        axes,
        [("$C_L$", "Lift Curve  $C_L$ vs $\\alpha$"),
         ("$C_D$", "Drag Polar  $C_D$ vs $\\alpha$")],
    ):
        ax.set_xlabel("Angle of Attack α (°)", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.axvline(15, color="gray", linestyle="--", linewidth=1.2, alpha=0.7,
                   label="Nominal α = 15°")
        ax.legend(fontsize=10)
        ax.set_facecolor("#f9f9f9")

    fig.suptitle(
        "Aerodynamic Sensitivity to Angle of Attack — 3 Key Designs",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    save(fig, "cl_cd_vs_alpha.png", out_dir)


# ═══════════════════════════════════════════════════════════════════════════════
# Plot 7: Operating envelope weight function
# ═══════════════════════════════════════════════════════════════════════════════

def plot_envelope_weight(cfg: dict, out_dir: Path) -> None:
    env = cfg["operating_envelope"]
    v = np.linspace(env["v_min"], env["v_max"], 500)
    centers = np.array([env["urban_center"], env["highway_center"], env["track_center"]])
    weights = np.array([env["urban_weight"], env["highway_weight"], env["track_weight"]])
    sig2    = float(env["gaussian_width"])
    names   = ["Urban", "Highway", "Track"]
    cols    = [GREEN, STEEL_BLUE, IIT_RED]

    fig, ax = plt.subplots(figsize=(11, 5))

    components = [w * np.exp(-((v - c)**2) / sig2) for w, c in zip(weights, centers)]
    total_w = sum(components)

    ax.fill_between(v, total_w, alpha=0.18, color="gray", label="Total $w(v)$")
    ax.plot(v, total_w, color="black", linewidth=2.5, label="Total $w(v)$")

    for comp, name, col in zip(components, names, cols):
        ax.fill_between(v, comp, alpha=0.25, color=col)
        ax.plot(v, comp, color=col, linewidth=1.8, linestyle="--", label=f"{name} component")

    for c, name, col in zip(centers, names, cols):
        ax.axvline(c, color=col, linestyle=":", linewidth=1.2, alpha=0.7)
        ax.text(c, ax.get_ylim()[1] * 0.95 if ax.get_ylim()[1] > 0 else 0.35,
                f"{name}\n{c:.0f} m/s", ha="center", fontsize=9,
                color=col, va="top",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.6))

    ax.set_xlabel("Vehicle speed $v$ (m/s)", fontsize=12)
    ax.set_ylabel("Envelope weight $w(v)$", fontsize=12)
    ax.set_title(
        "Operating-Envelope Weighting Function $w(v)$\n"
        "Objectives integrated: $J_{L/D} = \\int w(v)\\, C_{L/D}(v)\\, dv$",
        fontsize=12, fontweight="bold",
    )
    ax.legend(fontsize=10, loc="upper right")
    ax.set_facecolor("#f9f9f9")

    # Annotate km/h as well
    ax2 = ax.twiny()
    ax2.set_xlim(np.array(ax.get_xlim()) * 3.6)
    ax2.set_xlabel("Speed (km/h)", fontsize=10, color="gray")
    ax2.tick_params(colors="gray", labelsize=9)

    plt.tight_layout()
    save(fig, "envelope_weight.png", out_dir)


# ═══════════════════════════════════════════════════════════════════════════════
# Plot 8: ROM Validation scatter
# ═══════════════════════════════════════════════════════════════════════════════

def plot_rom_validation(
    snapshots: np.ndarray,
    parameters: np.ndarray,
    rom: PODROM,
    val_split: float,
    out_dir: Path,
) -> None:
    n_train = int(len(snapshots) * (1 - val_split))
    val_snaps  = snapshots[n_train:]
    val_params = parameters[n_train:]
    preds = rom.predict(val_params)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, qty, idx, col, label in zip(
        axes,
        ["$C_L$", "$C_D$"],
        [0, 1],
        [STEEL_BLUE, IIT_RED],
        ["Lift", "Drag"],
    ):
        true  = val_snaps[:, idx]
        pred  = preds[:, idx]
        mn, mx = true.min(), true.max()

        ax.scatter(true, pred, color=col, s=25, alpha=0.55, edgecolors="none")
        ax.plot([mn, mx], [mn, mx], "k--", linewidth=1.5, label="Perfect prediction")

        mae  = np.mean(np.abs(pred - true))
        rmse = np.sqrt(np.mean((pred - true) ** 2))
        r2   = 1 - np.sum((pred - true) ** 2) / (np.sum((true - true.mean()) ** 2) + 1e-12)

        ax.text(0.04, 0.95,
                f"MAE  = {mae:.5f}\nRMSE = {rmse:.5f}\n$R^2$ = {r2:.6f}",
                transform=ax.transAxes, fontsize=10, va="top",
                bbox=dict(boxstyle="round", fc="white", alpha=0.8))

        ax.set_xlabel(f"True {qty}", fontsize=12)
        ax.set_ylabel(f"Predicted {qty}", fontsize=12)
        ax.set_title(f"ROM Validation — {label} Coefficient", fontsize=11, fontweight="bold")
        ax.legend(fontsize=10)
        ax.set_facecolor("#f9f9f9")

    fig.suptitle(
        f"POD ROM Validation  ({len(val_snaps)} hold-out snapshots)",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    save(fig, "rom_validation.png", out_dir)


# ═══════════════════════════════════════════════════════════════════════════════
# Plot 9: L/D ratio along the Pareto front (standalone, presentation-clean)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_ld_along_front(
    merged_front: np.ndarray,
    w_eff: float,
    out_dir: Path,
) -> None:
    cl_m, cd_m = normalise_front(merged_front, w_eff)
    si = np.argsort(cl_m)
    cl_s, cd_s = cl_m[si], cd_m[si]
    ld_s = cl_s / (cd_s + 1e-10)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: L/D vs index
    ax = axes[0]
    ax.plot(np.arange(len(ld_s)), ld_s, color=STEEL_BLUE, linewidth=2.5)
    ax.fill_between(np.arange(len(ld_s)), ld_s, ld_s.min() - 0.05,
                    alpha=0.15, color=STEEL_BLUE)
    best_i = np.argmax(ld_s)
    ax.scatter(best_i, ld_s[best_i], color=GOLD, s=200, zorder=5,
               marker="*", edgecolors="black", linewidths=0.8,
               label=f"Best $L/D$ = {ld_s[best_i]:.3f}  (index {best_i})")
    ax.set_xlabel("Pareto index  (→ increasing $C_L$)", fontsize=12)
    ax.set_ylabel("$C_L / C_D$", fontsize=12)
    ax.set_title("Aerodynamic Efficiency Along Pareto Front", fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_facecolor("#f9f9f9")

    # Right: Scatter CL vs CD, colour-mapped by L/D
    ax2 = axes[1]
    sc = ax2.scatter(cl_s, cd_s, c=ld_s, cmap="RdYlGn", s=60, zorder=3, edgecolors="none")
    cbar = fig.colorbar(sc, ax=ax2, pad=0.01)
    cbar.set_label("$C_L/C_D$", fontsize=11)
    ax2.set_xlabel(r"Envelope-averaged $C_L$", fontsize=12)
    ax2.set_ylabel(r"Envelope-averaged $C_D$", fontsize=12)
    ax2.set_title("Pareto Front Coloured by $L/D$", fontsize=12, fontweight="bold")
    ax2.set_facecolor("#f9f9f9")

    fig.suptitle("Lift-to-Drag Efficiency Landscape", fontsize=13, fontweight="bold")
    plt.tight_layout()
    save(fig, "ld_along_front.png", out_dir)


# ═══════════════════════════════════════════════════════════════════════════════
# Plot 10: Sensitivity heatmap — control-point values along front
# ═══════════════════════════════════════════════════════════════════════════════

def plot_sensitivity_heatmap(
    merged_front: np.ndarray,
    merged_designs: np.ndarray,
    w_eff: float,
    out_dir: Path,
) -> None:
    cl_m, cd_m = normalise_front(merged_front, w_eff)
    si = np.argsort(cl_m)
    cl_s  = cl_m[si]
    des_s = merged_designs[si]   # (N, n_cp)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    n_cp = des_s.shape[1]

    for ax, vals, title, cmap in zip(
        axes,
        [des_s.T,                           # control-point values along front
         np.gradient(des_s, axis=0).T],     # rate of change along front
        ["Control-Point Values Along Pareto Front",
         "Rate of Change of Control Points Along Pareto Front"],
        ["RdBu_r", "PiYG"],
    ):
        im = ax.imshow(vals, aspect="auto", cmap=cmap, origin="lower",
                       extent=[0, len(cl_s) - 1, 0.5, n_cp + 0.5])
        cbar = fig.colorbar(im, ax=ax, pad=0.02)
        cbar.set_label("Value" if "Values" in title else "dValue/dindex", fontsize=10)

        ax.set_yticks(range(1, n_cp + 1))
        ax.set_yticklabels([f"$p_{{{i+1}}}$" for i in range(n_cp)], fontsize=11)
        ax.set_xlabel("Pareto index (→ increasing $C_L$)", fontsize=11)
        ax.set_ylabel("Bezier control point", fontsize=11)
        ax.set_title(title, fontsize=11, fontweight="bold")

    fig.suptitle(
        "Design Variable Evolution & Sensitivity Along Pareto Front",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    save(fig, "sensitivity_heatmap.png", out_dir)


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main(config_path: str) -> None:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    paths_cfg = cfg["paths"]
    data_dir  = ROOT / paths_cfg["results_data"]
    fig_dir   = ROOT / paths_cfg["results_figures"]
    fig_dir.mkdir(parents=True, exist_ok=True)

    # ── Load saved results ──────────────────────────────────────────
    res_path = data_dir / "optimization_results.json"
    if not res_path.exists():
        logger.error("Run scripts/run_pipeline.py first — results not found.")
        sys.exit(1)

    with open(res_path) as f:
        results = json.load(f)

    merged_front   = np.array(results["pareto_front"])
    merged_designs = np.array(results["pareto_designs"])
    nsga2_front    = np.array(results.get("nsga2_front", merged_front))
    eps_front_raw  = results.get("eps_front")
    eps_front      = np.array(eps_front_raw) if eps_front_raw else None

    snap_path = data_dir / "snapshots.npz"
    if not snap_path.exists():
        logger.error("snapshots.npz not found — run scripts/train_rom.py first.")
        sys.exit(1)

    snap_data  = np.load(snap_path)
    snapshots  = snap_data["snapshots"]
    parameters = snap_data["parameters"]

    # ── Re-instantiate objects ──────────────────────────────────────
    ds_cfg   = cfg["design_space"]
    aero_cfg = cfg["aerodynamics"]
    pod_cfg  = cfg["pod"]
    env_cfg  = cfg["operating_envelope"]

    design_space = DesignSpace(
        n_control_points=ds_cfg["n_control_points"],
        n_x_stations=ds_cfg["n_x_stations"],
        alpha_min=ds_cfg["alpha_min"],
        alpha_max=ds_cfg["alpha_max"],
        h_min=ds_cfg["h_min"],
        h_max=ds_cfg["h_max"],
        camber_min=ds_cfg["camber_min"],
        camber_max=ds_cfg["camber_max"],
    )

    aero_model = ThinAirfoilModel(
        rho=aero_cfg["rho"],
        s_ref=aero_cfg["s_ref"],
        aspect_ratio=aero_cfg["aspect_ratio"],
        cd_parasitic_base=aero_cfg["cd_parasitic_base"],
    )

    rom = PODROM(
        n_modes=pod_cfg["n_modes"],
        rbf_kernel=pod_cfg["rbf_kernel"],
        rbf_regularization=pod_cfg["rbf_regularization"],
        rbf_smoothing=pod_cfg["rbf_smoothing"],
    )
    val_split = pod_cfg["validation_split"]
    n_train   = int(len(snapshots) * (1 - val_split))
    rom.train(snapshots[:n_train], parameters[:n_train])

    # ── Compute normalisation constant ──────────────────────────────
    w_eff = compute_w_eff(env_cfg["v_min"], env_cfg["v_max"], cfg)
    logger.info("Effective weight integral W_eff = %.4f m/s", w_eff)
    cl_eff, cd_eff = normalise_front(merged_front, w_eff)
    logger.info("Effective CL range: [%.5f, %.5f]", cl_eff.min(), cl_eff.max())
    logger.info("Effective CD range: [%.5f, %.5f]", cd_eff.min(), cd_eff.max())
    logger.info("Best L/D (effective): %.4f", (cl_eff / (cd_eff + 1e-10)).max())

    # ── Generate all figures ────────────────────────────────────────
    logger.info("Generating presentation figures…")

    plot_pareto_front_fixed(merged_front, nsga2_front, eps_front, w_eff, fig_dir)
    plot_tradeoff_curve(merged_front, w_eff, fig_dir)
    plot_camber_shapes(merged_front, merged_designs, design_space, w_eff, fig_dir)
    plot_aero_polar(merged_front, merged_designs, design_space, aero_model, w_eff, fig_dir)
    plot_ground_effect(merged_front, merged_designs, design_space, aero_model, w_eff, fig_dir)
    plot_cl_cd_vs_alpha(merged_front, merged_designs, design_space, aero_model, w_eff, fig_dir)
    plot_envelope_weight(cfg, fig_dir)
    plot_rom_validation(snapshots, parameters, rom, val_split, fig_dir)
    plot_ld_along_front(merged_front, w_eff, fig_dir)
    plot_sensitivity_heatmap(merged_front, merged_designs, w_eff, fig_dir)

    logger.info("All 10 figures saved to %s", fig_dir)
    logger.info("")
    logger.info("Figures generated:")
    for p in sorted(fig_dir.glob("*.png")):
        logger.info("  %s", p.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate all presentation plots")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()
    main(args.config)
