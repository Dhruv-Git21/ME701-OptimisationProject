"""
Full end-to-end optimisation pipeline.

Execution order
---------------
1. Load configuration from config/config.yaml
2. Initialise design space and aerodynamic model
3. Generate snapshots (LHS × operating sweep)
4. Train and validate POD ROM
5. Run NSGA-II
6. Run ε-Constraint
7. Merge and deduplicate Pareto fronts
8. Pareto-structure diagnostics
9. Generate all figures
10. Export results to results/data/

Usage
-----
    python scripts/run_pipeline.py [--config config/config.yaml]
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import yaml

# Make sure the project root is on sys.path when running as a script
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.aerodynamics import ThinAirfoilModel
from src.geometry import DesignSpace
from src.rom import SnapshotGenerator, PODROM
from src.optimization import ObjectiveFunctionals, NSGA2Optimizer, EpsilonConstraintOptimizer
from src.diagnostics import ParetoAnalyzer
from src.visualization import ParetoPlotter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

SEPARATOR = "=" * 70


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_objects(cfg: dict):
    """Instantiate all model objects from the loaded config."""
    ds_cfg = cfg["design_space"]
    aero_cfg = cfg["aerodynamics"]
    env_cfg = cfg["operating_envelope"]
    snap_cfg = cfg["snapshot_generation"]
    pod_cfg = cfg["pod"]
    nsga_cfg = cfg["nsga2"]
    eps_cfg = cfg["epsilon_constraint"]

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

    snapshot_gen = SnapshotGenerator(
        design_space=design_space,
        aero_model=aero_model,
        n_design_samples=snap_cfg["n_design_samples"],
        n_alphas=snap_cfg["n_alphas"],
        n_heights=snap_cfg["n_heights"],
        random_seed=snap_cfg["random_seed"],
    )

    rom = PODROM(
        n_modes=pod_cfg["n_modes"],
        rbf_kernel=pod_cfg["rbf_kernel"],
        rbf_regularization=pod_cfg["rbf_regularization"],
        rbf_smoothing=pod_cfg["rbf_smoothing"],
    )

    return design_space, aero_model, snapshot_gen, rom, nsga_cfg, eps_cfg, env_cfg, pod_cfg


def main(config_path: str = "config/config.yaml") -> None:
    cfg = load_config(config_path)
    paths_cfg = cfg["paths"]
    data_dir = ROOT / paths_cfg["results_data"]
    fig_dir = ROOT / paths_cfg["results_figures"]
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    (
        design_space, aero_model, snapshot_gen, rom,
        nsga_cfg, eps_cfg, env_cfg, pod_cfg,
    ) = build_objects(cfg)

    # ── Phase 1: Snapshots ───────────────────────────────────────────
    logger.info(SEPARATOR)
    logger.info("PHASE 1 — SNAPSHOT GENERATION")
    logger.info(SEPARATOR)
    snapshots, parameters = snapshot_gen.generate()

    # Save snapshots for use by generate_presentation_plots.py
    import numpy as _np
    _np.savez(data_dir / "snapshots.npz", snapshots=snapshots, parameters=parameters)
    logger.info("Snapshots saved to %s/snapshots.npz", data_dir)

    # ── Phase 2: POD ROM ─────────────────────────────────────────────
    logger.info(SEPARATOR)
    logger.info("PHASE 2 — POD ROM TRAINING")
    logger.info(SEPARATOR)

    val_split = pod_cfg["validation_split"]
    n_train = int(len(snapshots) * (1.0 - val_split))
    rom.train(snapshots[:n_train], parameters[:n_train])

    val_metrics = rom.validate(snapshots[n_train:], parameters[n_train:])
    logger.info(
        "ROM validation — mean_err=%.4f  std=%.4f  max=%.4f  CL_MAE=%.5f  CD_MAE=%.5f",
        val_metrics["mean_error"],
        val_metrics["std_error"],
        val_metrics["max_error"],
        val_metrics["per_output"]["CL_mae"],
        val_metrics["per_output"]["CD_mae"],
    )

    # ── Phase 3: Objective functionals ───────────────────────────────
    objectives = ObjectiveFunctionals(
        rom=rom,
        v_min=env_cfg["v_min"],
        v_max=env_cfg["v_max"],
        urban_center=env_cfg["urban_center"],
        highway_center=env_cfg["highway_center"],
        track_center=env_cfg["track_center"],
        urban_weight=env_cfg["urban_weight"],
        highway_weight=env_cfg["highway_weight"],
        track_weight=env_cfg["track_weight"],
        gaussian_width=env_cfg["gaussian_width"],
    )

    # ── Phase 4: NSGA-II ─────────────────────────────────────────────
    logger.info(SEPARATOR)
    logger.info("PHASE 3 — NSGA-II OPTIMISATION")
    logger.info(SEPARATOR)

    nsga2 = NSGA2Optimizer(
        objectives=objectives,
        design_space=design_space,
        population_size=nsga_cfg["population_size"],
        generations=nsga_cfg["generations"],
        crossover_prob=nsga_cfg["crossover_prob"],
        crossover_eta=nsga_cfg["crossover_eta"],
        mutation_eta=nsga_cfg["mutation_eta"],
        seed=nsga_cfg["seed"],
        alpha_nominal=eps_cfg["alpha_nominal"],
    )
    nsga2_designs, nsga2_front, nsga2_time = nsga2.run()

    # ── Phase 5: ε-Constraint ─────────────────────────────────────────
    logger.info(SEPARATOR)
    logger.info("PHASE 4 — ε-CONSTRAINT OPTIMISATION")
    logger.info(SEPARATOR)

    eps_opt = EpsilonConstraintOptimizer(
        objectives=objectives,
        design_space=design_space,
        n_divisions=eps_cfg["n_divisions"],
        n_restarts=eps_cfg["n_restarts"],
        max_iter=eps_cfg["max_iter"],
        tolerance=eps_cfg["tolerance"],
        alpha_nominal=eps_cfg["alpha_nominal"],
    )
    eps_designs, eps_front, eps_time = eps_opt.run()

    # ── Phase 6: Merge & diagnostics ─────────────────────────────────
    logger.info(SEPARATOR)
    logger.info("PHASE 5 — PARETO MERGING & DIAGNOSTICS")
    logger.info(SEPARATOR)

    merged_designs, merged_front = ParetoAnalyzer.merge_fronts(
        nsga2_designs, nsga2_front, eps_designs, eps_front
    )

    analyzer = ParetoAnalyzer(merged_front, merged_designs)
    diag = analyzer.summary()
    trade_rates = analyzer.trade_off_rates()

    logger.info("Diagnostics:")
    logger.info("  Points: %d", diag["n_points"])
    logger.info("  Convexity: %s", diag["convexity"]["conclusion"])
    logger.info("  Knee points: %d", diag["n_knees"])
    logger.info("  Best L/D: %.3f", diag["best_ld"])
    logger.info("  Max CL: %.4f", diag["max_cl"])
    logger.info("  Min CD: %.5f", diag["min_cd"])

    # ── Phase 7: Visualisation ────────────────────────────────────────
    logger.info(SEPARATOR)
    logger.info("PHASE 6 — VISUALISATION")
    logger.info(SEPARATOR)

    plotter = ParetoPlotter(output_dir=fig_dir)
    plotter.plot_pareto_front(
        merged_front,
        knee_indices=diag["knee_indices"],
        nsga2_front=nsga2_front,
        eps_front=eps_front,
    )
    plotter.plot_design_evolution(merged_designs, merged_front)
    plotter.plot_trade_off_rates(trade_rates)
    plotter.plot_pod_energy(rom.mode_energy_cumulative)
    plotter.plot_dashboard(
        merged_front, merged_designs, trade_rates,
        rom.mode_energy_cumulative, diag["knee_indices"],
    )

    # ── Phase 8: Export ───────────────────────────────────────────────
    logger.info(SEPARATOR)
    logger.info("PHASE 7 — RESULTS EXPORT")
    logger.info(SEPARATOR)

    results = {
        "pareto_front": merged_front.tolist(),
        "pareto_designs": merged_designs.tolist(),
        "nsga2_front": nsga2_front.tolist(),
        "eps_front": eps_front.tolist(),
        "diagnostics": diag,
        "rom_validation": val_metrics,
        "timings": {
            "nsga2_s": nsga2_time,
            "epsilon_s": eps_time,
            "total_s": nsga2_time + eps_time,
        },
        "config": cfg,
    }

    out_path = data_dir / "optimization_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Results saved to %s", out_path)

    # ── Final summary ─────────────────────────────────────────────────
    logger.info(SEPARATOR)
    logger.info("OPTIMISATION COMPLETE")
    logger.info(SEPARATOR)
    logger.info("  Total Pareto points : %d", diag["n_points"])
    logger.info("  NSGA-II             : %d pts  (%.1fs)", len(nsga2_designs), nsga2_time)
    logger.info("  ε-Constraint        : %d pts  (%.1fs)", len(eps_designs), eps_time)
    logger.info("  CL range            : [%.4f, %.4f]", *diag["cl_range"])
    logger.info("  CD range            : [%.5f, %.5f]", *diag["cd_range"])
    logger.info("  Best L/D            : %.3f", diag["best_ld"])
    logger.info("  Convexity           : %s", diag["convexity"]["conclusion"])
    logger.info("  Figures saved to    : %s", fig_dir)
    logger.info("  Data saved to       : %s", data_dir)
    logger.info(SEPARATOR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full optimisation pipeline")
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to config YAML (default: config/config.yaml)",
    )
    args = parser.parse_args()
    main(args.config)
