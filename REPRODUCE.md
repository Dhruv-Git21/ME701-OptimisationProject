# Reproducing All Main Results

## Prerequisites

- Python 3.9+, pip
- ~500 MB disk space, ~30–60 min compute

## Steps

```bash
# 1. Set up environment
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Run full pipeline
python scripts/run_pipeline.py

# 3. Verify key outputs
# results/figures/pareto_front.png     — 100-point convex Pareto front
# results/figures/pod_energy_spectrum.png — Mode 1 captures 99% energy
# results/data/optimization_results.json — Full numerical results
```

## Expected Output Summary

- ROM R² = 1.000 on held-out validation set
- 100 Pareto-optimal designs, C_L ∈ [1.61, 1.68]
- Convex front topology, 6 knee points identified
- Trade-off rates: non-monotonic in [−0.07, −0.04]

## Fast Check (~2 min)

```bash
python scripts/train_rom.py
# Validates ROM: prints CL_MAE, CD_MAE, cumulative mode energy
```

## Tests

```bash
python -m pytest tests/ -v
# All tests should pass
```

## Configuration

All hyperparameters in `config/config.yaml`. Do not modify for exact reproduction.  
Fixed seeds: `nsga2.seed = 42`, `snapshot_generation.random_seed = 42`.
