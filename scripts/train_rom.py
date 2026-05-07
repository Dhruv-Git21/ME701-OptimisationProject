"""
Standalone ROM training script.

Generates snapshots and trains the POD ROM, saving the trained model
to results/data/pod_rom.npz for later use by the optimisation scripts.

Usage
-----
    python scripts/train_rom.py [--config config/config.yaml]
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.aerodynamics import ThinAirfoilModel
from src.geometry import DesignSpace
from src.rom import SnapshotGenerator, PODROM
from src.visualization import ParetoPlotter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main(config_path: str) -> None:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    ds_cfg = cfg["design_space"]
    aero_cfg = cfg["aerodynamics"]
    snap_cfg = cfg["snapshot_generation"]
    pod_cfg = cfg["pod"]
    paths_cfg = cfg["paths"]

    data_dir = ROOT / paths_cfg["results_data"]
    fig_dir = ROOT / paths_cfg["results_figures"]
    data_dir.mkdir(parents=True, exist_ok=True)

    design_space = DesignSpace(**{
        k: ds_cfg[k] for k in (
            "n_control_points", "n_x_stations",
            "alpha_min", "alpha_max", "h_min", "h_max",
            "camber_min", "camber_max",
        )
    })

    aero_model = ThinAirfoilModel(
        rho=aero_cfg["rho"],
        s_ref=aero_cfg["s_ref"],
        aspect_ratio=aero_cfg["aspect_ratio"],
        cd_parasitic_base=aero_cfg["cd_parasitic_base"],
    )

    gen = SnapshotGenerator(
        design_space=design_space,
        aero_model=aero_model,
        n_design_samples=snap_cfg["n_design_samples"],
        n_alphas=snap_cfg["n_alphas"],
        n_heights=snap_cfg["n_heights"],
        random_seed=snap_cfg["random_seed"],
    )

    snapshots, parameters = gen.generate()

    val_split = pod_cfg["validation_split"]
    n_train = int(len(snapshots) * (1 - val_split))
    train_snaps, train_params = snapshots[:n_train], parameters[:n_train]
    val_snaps, val_params = snapshots[n_train:], parameters[n_train:]

    rom = PODROM(
        n_modes=pod_cfg["n_modes"],
        rbf_kernel=pod_cfg["rbf_kernel"],
        rbf_regularization=pod_cfg["rbf_regularization"],
        rbf_smoothing=pod_cfg["rbf_smoothing"],
    )
    rom.train(train_snaps, train_params)

    metrics = rom.validate(val_snaps, val_params)
    logger.info(
        "Validation — mean_err=%.4f  max_err=%.4f  CL_MAE=%.5f  CD_MAE=%.5f",
        metrics["mean_error"],
        metrics["max_error"],
        metrics["per_output"]["CL_mae"],
        metrics["per_output"]["CD_mae"],
    )

    # Save snapshot data
    np.savez(
        data_dir / "snapshots.npz",
        snapshots=snapshots,
        parameters=parameters,
    )
    logger.info("Snapshots saved to %s/snapshots.npz", data_dir)

    # Plot POD energy
    plotter = ParetoPlotter(output_dir=fig_dir)
    plotter.plot_pod_energy(rom.mode_energy_cumulative)
    logger.info("POD energy plot saved.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train POD ROM")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()
    main(args.config)
