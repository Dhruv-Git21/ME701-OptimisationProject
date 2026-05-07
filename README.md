# ME701 — Multi-Objective Functional Shape Optimisation of a Ground-Effect Rear Wing

**IIT Bombay | Department of Mechanical Engineering | April 2026**

Authors: **Dhruv Goyal (23B2122)** and **Dev Suthar (23B2233)**

> *Reduced-Order Modelling and Pareto-Structure Analysis*

---

## Overview

This repository contains the complete, reproducible Python pipeline for the ME701 course project. We develop a principled multi-objective framework to optimise the camber-line shape of a ground-effect rear wing:

- The camber-line function γ(x) is treated as the design variable (calculus-of-variations framing), parameterised as a Bernstein–Bezier curve with 5 control points.
- Objective functionals J_L and J_D integrate aerodynamic performance over an operating-envelope weight w(v) spanning urban, highway, and track regimes.
- A POD Reduced-Order Model (trained on 3,840 snapshots) provides 10³× speedup for the many-query optimisation.
- NSGA-II and ε-constraint methods compute a 100-point Pareto front with full structure analysis.

---

## Key Results

| Metric | Value |
|--------|-------|
| ROM R² (held-out) | 1.000 |
| POD Mode 1 energy | 99% |
| Total Pareto points | 100 |
| C_L range (envelope-averaged) | [1.61, 1.68] |
| Pareto front topology | Convex |
| Knee points | 6 |
| Best L/D | ~8.97 |
| Trade-off rate range | −0.07 to −0.04 |

---

## Quickstart

```bash
# Clone
git clone https://github.com/Dhruv-Git21/ME701-OptimisationProject.git
cd ME701-OptimisationProject

# Environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run full pipeline (~30–60 min)
python scripts/run_pipeline.py

# Results → results/data/ and results/figures/
```

---

## Repository Structure

```
ME701-OptimisationProject/
│
├── src/
│   ├── geometry/         Bezier camber-line parameterisation
│   ├── aerodynamics/     Thin-airfoil + Prandtl ground-effect model
│   ├── rom/              POD ROM: snapshot generator + SVD + RBF interpolation
│   ├── optimization/     Objective functionals, NSGA-II wrapper, ε-constraint
│   ├── diagnostics/      Pareto topology, knee detection, trade-off rates
│   └── visualization/    Publication figures
│
├── scripts/
│   ├── run_pipeline.py   Full end-to-end pipeline (entry point)
│   ├── train_rom.py      ROM training only (~2 min)
│   └── run_optimization.py  Optimisation only
│
├── config/
│   └── config.yaml       All hyperparameters (fixed seeds for reproducibility)
│
├── tests/                Unit tests (aerodynamics, rom, optimization)
├── notebooks/            Jupyter notebooks (exploratory analysis)
└── requirements.txt      Python dependencies
```

---

## Mathematical Formulation

**Design variable:** Camber-line function γ: [0,1] → ℝ as a Bezier curve  
**Objective functionals:**

```
J_L[γ,α] = -∫ w(v) · C_L(γ,α,v,h) dv    (maximise lift)
J_D[γ,α] =  ∫ w(v) · C_D(γ,α,v,h) dv    (minimise drag)
```

where w(v) is a Gaussian-mixture operating-envelope weight.

---

## Dependencies

Python 3.9+, numpy ≥ 1.23, scipy ≥ 1.9, pymoo ≥ 0.6, scikit-learn ≥ 1.2, matplotlib ≥ 3.6, seaborn ≥ 0.12, pyyaml ≥ 6.0, tqdm ≥ 4.60.

---

## Reproducibility

All random seeds are fixed in `config/config.yaml` (`seed: 42`). Running `python scripts/run_pipeline.py` on any platform with Python 3.9+ and the specified dependencies should reproduce the paper's results to within floating-point tolerance.

For step-by-step reproduction instructions, see [`REPRODUCE.md`](REPRODUCE.md).

---

## Citation

```
Goyal, D. and Suthar, D. (2026). Multi-Objective Functional Shape Optimisation
of a Ground-Effect Rear Wing: Reduced-Order Modelling and Pareto-Structure Analysis.
ME701 Course Project, IIT Bombay.
```

---

*ME701 — Optimisation in Engineering Design | IIT Bombay*
