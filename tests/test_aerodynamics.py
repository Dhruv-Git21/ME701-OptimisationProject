"""Unit tests for the thin-airfoil aerodynamic model."""

import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.aerodynamics import ThinAirfoilModel


@pytest.fixture
def model() -> ThinAirfoilModel:
    return ThinAirfoilModel()


def flat_camber(n: int = 50) -> np.ndarray:
    return np.zeros(n)


def test_cl_increases_with_alpha(model):
    gamma = flat_camber()
    cl_low, _ = model.compute_forces(alpha=0.0, gamma=gamma, h=100, v=30)
    cl_high, _ = model.compute_forces(alpha=10.0, gamma=gamma, h=100, v=30)
    assert cl_high > cl_low


def test_cd_positive(model):
    gamma = flat_camber()
    _, cd = model.compute_forces(alpha=5.0, gamma=gamma, h=100, v=30)
    assert cd > 0.0


def test_ground_effect_reduces_induced_drag(model):
    gamma = flat_camber()
    _, cd_close = model.compute_forces(alpha=10.0, gamma=gamma, h=40, v=30)
    _, cd_far = model.compute_forces(alpha=10.0, gamma=gamma, h=200, v=30)
    assert cd_close < cd_far


def test_positive_camber_increases_cl(model):
    flat = flat_camber()
    cambered = np.linspace(0.0, 0.1, 50)
    cl_flat, _ = model.compute_forces(alpha=5.0, gamma=flat, h=100, v=30)
    cl_cam, _ = model.compute_forces(alpha=5.0, gamma=cambered, h=100, v=30)
    assert cl_cam > cl_flat


def test_cd_clipped_above_zero(model):
    gamma = flat_camber()
    _, cd = model.compute_forces(alpha=0.0, gamma=gamma, h=100, v=30)
    assert cd >= 1e-4
