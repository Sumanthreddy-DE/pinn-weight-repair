# Subject provenance

Byte-identical copies, vendored 2026-11-05 so the project runs on the VPS without the
laptop's thesis tree. Never edit these files; `.gitattributes` keeps their bytes (`-text`).

| File | Source (laptop) | md5 |
|---|---|---|
| `three_layer_interphase.py` | `Thesis/Thesis_Final/Thesis_Project/nn/src/csa/physics/three_layer_interphase.py` (two-step MT, fixed 2026-02-24) | `a22f6e4af9746375145eb1a3ec063f9d` |
| `three_layer_interphase_single_step.py` | `Projects/_archive/PINN-for-composite-interface-identification/src/physics/three_layer_interphase.py` (single-step, pre-fix) | `c1c64696e2e93a69da58b5e05f214b23` |
| `extended_interface.py` | `Thesis_Project/nn/src/csa/physics/extended_interface.py` (EGIM) | `830b033f4d4cc8b3a9ef0d1e144c3994` |
| `pinn.py` | `Thesis_Project/nn/src/csa/models/pinn.py` | `41ef4048642ed9357fad44b9883cacbf` |
| `checkpoints/pinn_best.pt` | archive `checkpoints/v2/pinn_best.pt` (= thesis `nn/checkpoints/csa/pinn_best.pt`) | `005f4a0eaca5555091703030cae04a7c` |
| `checkpoints/dataset_cache.json` | archive `checkpoints/v2/` — the 50k EGIM-forward training samples | `d4be5b297d922061af60606dd774b910` |
| `checkpoints/training_config.json` | archive `checkpoints/v2/` | `d87ce3d97ed5af295f332812505a1227` |
| `checkpoints/training_history.json` | archive `checkpoints/v2/` | `0300a081a8f27cd6d094a78ad5952672` |
| `checkpoints/3layer_data.json` | archive `data/3layer_data.json` — 500 single-step three-layer samples (weight 0.1 in training) | `84ec2f6c6310012943e37aec20c5f088` |

Gotcha: `pinn.py` line 195 lazily imports `src.csa.physics.extended_interface` inside its
physics-loss helper. Inference (`PINN.predict`) never reaches it. A retrain must load EGIM
by path instead (see `scripts/probe_mt_gap.py` `load()`), not edit this file.
