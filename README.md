# pinn-weight-repair

Can an LLM agent repair a known failure in my master-thesis PINN by editing its weights
directly — no gradients — and does the repair hold on held-out configs?

## Result: negative

Under a frozen protocol, none of three LLM weight-editing pilots improved held-out G_eff
over the unchanged network. A retrain on the available data was far stronger. This is a
negative pilot result, not a general claim that LLM weight repair is impossible.

| Arm | Test G pass | Test K pass | Fixed of 175 reachable G failures |
|---|---:|---:|---:|
| B0 unchanged net | 56.4% | 81.6% | 0 |
| B1 gradient fine-tune | 57.6% | 76.2% | 30 |
| B2 retrain | 90.2% | 94.0% | 167 |
| LLM pilot 1 / 2 / 3 | 55.8 / 53.8 / 49.0% | 81.6 / 80.0 / 70.8% | 1 / 11 / 17 |

Full method, OOD scores and per-pilot details:
[`docs/design-docs/2026-11-07-pilot-results.md`](docs/design-docs/2026-11-07-pilot-results.md).
The subject network comes from
[PINN-for-composite-interface-identification](https://github.com/Sumanthreddy-DE/PINN-for-composite-interface-identification).

## Setup

- **Subject:** thesis CSA PINN, vendored byte-identical into `src/subject/` (checkpoint
  `pinn_best.pt`, EGIM + three-layer physics; sources and md5s in `src/subject/PROVENANCE.md`).
  Never edit those files.
- **Failure to repair:** G_eff pass rate 56% vs K_eff 82% on the thesis's 500 random
  configs. The two-step Mori-Tanaka bug does **not** explain it (settled 2026-11-05,
  `scripts/probe_mt_gap.py`): scored against the old single-step targets, G pass drops to
  53%. A direct EGIM fit reaches 91% G pass, and 175 of the net's 218 G failures are
  reachable — so the failure is the network's inverse error, and each of those configs
  is known to be reachable (oracle parameters are not unique, so repairs are scored on
  K/G outputs only). Repair target = those reachable configs.
- **Baselines:** unchanged net · gradient fine-tune on the same diagnostic budget ·
  retrain with the fix the diagnosis points to (the corrected-targets retrain touches
  only 500 of 55,500 training samples, so it is kept as a control at most).
- **Rules:** agent sees a dev set only; test configs never in its sandbox; fixed budget
  (3 pilot runs) + stop condition; a null result gets written up too.
- **Hardware:** CPU is enough for every step (no GPU).
- **Plan:** `docs/exec-plans/active/2026-11-05-pilot.md`.

Status: pilot complete (2026-11-07), negative result.
