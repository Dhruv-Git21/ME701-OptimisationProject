"""Unit tests for snapshot generation and POD ROM."""

import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.aerodynamics import ThinAirfoilModel
from src.geometry import DesignSpace
from src.rom import SnapshotGenerator, PODROM


@pytest.fixture
def small_snapshots():
    """Generate a small snapshot set for fast test execution."""
    ds = DesignSpace(n_control_points=3)
    aero = ThinAirfoilModel()
    gen = SnapshotGenerator(
        design_space=ds,
        aero_model=aero,
        n_design_samples=10,
        n_alphas=4,
        n_heights=3,
        random_seed=0,
    )
    return gen.generate(), ds


def test_snapshot_shape(small_snapshots):
    (snaps, params), ds = small_snapshots
    assert snaps.shape[1] == 2
    assert params.shape[1] == 2 + ds.n_control_points
    assert snaps.shape[0] == params.shape[0]


def test_snapshot_cl_range(small_snapshots):
    (snaps, _), _ = small_snapshots
    # CL should be within a physically reasonable range for thin airfoil
    assert snaps[:, 0].min() > -5.0
    assert snaps[:, 0].max() < 15.0


def test_rom_trains_without_error(small_snapshots):
    (snaps, params), _ = small_snapshots
    rom = PODROM(n_modes=3)
    rom.train(snaps, params)
    assert rom.is_trained


def test_rom_predict_shape(small_snapshots):
    (snaps, params), _ = small_snapshots
    rom = PODROM(n_modes=3)
    rom.train(snaps, params)
    preds = rom.predict(params[:5])
    assert preds.shape == (5, 2)


def test_rom_predict_forces(small_snapshots):
    (snaps, params), _ = small_snapshots
    rom = PODROM(n_modes=3)
    rom.train(snaps, params)
    cl, cd = rom.predict_forces(params[:3])
    assert cl.shape == (3,)
    assert cd.shape == (3,)


def test_rom_validation_metrics(small_snapshots):
    (snaps, params), _ = small_snapshots
    rom = PODROM(n_modes=3)
    n_train = int(len(snaps) * 0.8)
    rom.train(snaps[:n_train], params[:n_train])
    metrics = rom.validate(snaps[n_train:], params[n_train:])
    assert "mean_error" in metrics
    assert metrics["mean_error"] >= 0.0


def test_rom_not_trained_raises(small_snapshots):
    (snaps, params), _ = small_snapshots
    rom = PODROM(n_modes=3)
    with pytest.raises(RuntimeError):
        rom.predict(params[:2])
