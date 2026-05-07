"""Unit tests for objective functionals and Pareto diagnostics."""

import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.aerodynamics import ThinAirfoilModel
from src.geometry import DesignSpace
from src.rom import SnapshotGenerator, PODROM
from src.optimization import ObjectiveFunctionals
from src.diagnostics import ParetoAnalyzer


@pytest.fixture(scope="module")
def trained_rom():
    ds = DesignSpace(n_control_points=3)
    aero = ThinAirfoilModel()
    gen = SnapshotGenerator(
        design_space=ds,
        aero_model=aero,
        n_design_samples=15,
        n_alphas=5,
        n_heights=4,
        random_seed=1,
    )
    snaps, params = gen.generate()
    rom = PODROM(n_modes=3)
    rom.train(snaps, params)
    return rom, ds


def test_j_lift_is_negative(trained_rom):
    rom, ds = trained_rom
    obj = ObjectiveFunctionals(rom=rom)
    lb, ub = ds.bounds()
    x = (lb + ub) / 2.0
    j_l = obj.J_lift(x, alpha=10.0)
    assert j_l < 0.0, "J_L should be negative (we negate CL to minimise)"


def test_j_drag_is_positive(trained_rom):
    rom, ds = trained_rom
    obj = ObjectiveFunctionals(rom=rom)
    lb, ub = ds.bounds()
    x = (lb + ub) / 2.0
    j_d = obj.J_drag(x, alpha=10.0)
    assert j_d > 0.0


def test_pareto_merge_dedup():
    front_a = np.array([[0.0, 1.0], [0.5, 0.8]])
    front_b = np.array([[0.5, 0.8], [1.0, 0.5]])   # one duplicate
    designs_a = np.zeros((2, 3))
    designs_b = np.zeros((2, 3))

    merged_d, merged_f = ParetoAnalyzer.merge_fronts(
        designs_a, front_a, designs_b, front_b, dedup_threshold=1e-4
    )
    assert len(merged_f) == 3, "Duplicate should be removed"


def test_pareto_analyzer_summary():
    # Simple convex front
    front = np.column_stack([
        np.linspace(-2.0, -0.5, 20),
        np.linspace(0.1, 0.6, 20),
    ])
    designs = np.random.rand(20, 3)
    analyzer = ParetoAnalyzer(front, designs)
    summary = analyzer.summary()
    assert summary["n_points"] == 20
    assert "convexity" in summary
    assert "best_ld" in summary


def test_trade_off_rates_shape():
    front = np.column_stack([
        np.linspace(-1.5, -0.5, 10),
        np.linspace(0.05, 0.3, 10),
    ])
    designs = np.random.rand(10, 3)
    analyzer = ParetoAnalyzer(front, designs)
    rates = analyzer.trade_off_rates()
    assert len(rates) == 9
