"""
Run optimisation only (assumes snapshots.npz already exists from train_rom.py).

Loads snapshot data from results/data/snapshots.npz, re-trains the ROM,
then runs NSGA-II and ε-Constraint.  Useful for hyperparameter sweeps
without regenerating snapshots.

Usage
-----
    python scripts/run_optimization.py [--config config/config.yaml]
                                       [--method {nsga2,epsilon,both}]
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.geometry import DesignSpace
from src.rom import PODROM
from src.optimization import ObjectiveFunctionals, NSGA2Optimizer, EpsilonConstraintOptimizer
from src.diagnostics import ParetoAnalyzer
from src.visualization import ParetoPlotter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main(config_path: str, method: str = "both") -> None:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    paths_cfg = cfg["paths"]
    data_dir = ROOT / paths_cfg["results_data"]
    fig_dir = ROOT / paths_cfg["results_figures"]

    snap_path = data_dir / "snapshots.npz"
    if not snap_path.exists():
        logger.error(
            "Snapshots not found at %s — run train_rom.py first.", snap_path
        )
        sys.exit(1)

    data = np.load(snap_path)
    snapshots = data["snapshots"]
    parameters = data["parameters"]

    ds_cfg = cfg["design_space"]
    pod_cfg = cfg["pod"]
    env_cfg = cfg["operating_envelope"]
    nsga_cfg = cfg["nsga2"]
    eps_cfg = cfg["epsilon_constraint"]

    design_space = DesignSpace(**{
        k: ds_cfg[k] for k in (
            "n_control_points", "n_x_stations",
            "alpha_min", "alpha_max", "h_min", "h_max",
            "camber_min", "camber_max",
        )
    })

    val_split = pod_cfg["validation_split"]
    n_train = int(len(snapshots) * (1 - val_split))
    rom = PODROM(
        n_modes=pod_cfg["n_modes"],
        rbf_kernel=pod_cfg["rbf_kernel"],
        rbf_regularization=pod_cfg["rbf_regularization"],
        rbf_smoothing=pod_cfg["rbf_smoothing"],
    )
    rom.train(snapshots[:n_train], parameters[:n_train])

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

    nsga2_designs = nsga2_front = eps_designs = eps_front = None
    nsga2_time = eps_time = 0.0

    if method in ("nsga2", "both"):
        opt = NSGA2Optimizer(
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
        nsga2_designs, nsga2_front, nsga2_time = opt.run()

    if method in ("epsilon", "both"):
        opt = EpsilonConstraintOptimizer(
            objectives=objectives,
            design_space=design_space,
            n_divisions=eps_cfg["n_divisions"],
            n_restarts=eps_cfg["n_restarts"],
            max_iter=eps_cfg["max_iter"],
            tolerance=eps_cfg["tolerance"],
            alpha_nominal=eps_cfg["alpha_nominal"],
        )
        eps_designs, eps_front, eps_time = opt.run()

    # Merge whichever fronts we have
    if nsga2_front is not None and eps_front is not None:
        merged_designs, merged_front = ParetoAnalyzer.merge_fronts(
            nsga2_designs, nsga2_front, eps_designs, eps_front
        )
    elif nsga2_front is not None:
        merged_designs, merged_front = nsga2_designs, nsga2_front
    else:
        merged_designs, merged_front = eps_designs, eps_front

    analyzer = ParetoAnalyzer(merged_front, merged_designs)
    diag = analyzer.summary()
    trade_rates = analyzer.trade_off_rates()

    plotter = ParetoPlotter(output_dir=fig_dir)
    plotter.plot_pareto_front(
        merged_front,
        knee_indices=diag["knee_indices"],
        nsga2_front=nsga2_front,
        eps_front=eps_front,
    )
    plotter.plot_design_evolution(merged_designs, merged_front)
    plotter.plot_trade_off_rates(trade_rates)

    results = {
        "pareto_front": merged_front.tolist(),
        "pareto_designs": merged_designs.tolist(),
        "diagnostics": diag,
        "timings": {"nsga2_s": nsga2_time, "epsilon_s": eps_time},
    }
    out = data_dir / "optimization_results.json"
    with open(out, "w") as fp:
        json.dump(results, fp, indent=2)
    logger.info("Results saved to %s", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run optimisation only")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument(
        "--method", choices=["nsga2", "epsilon", "both"], default="both"
    )
    args = parser.parse_args()
    main(args.config, args.method)
