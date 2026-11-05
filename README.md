# pinn-weight-repair

Can an LLM agent repair a known failure in my master-thesis PINN by editing its weights
directly — no gradients — and does the repair hold on held-out configs?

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
- **Seed and source notes:** `../_ideas/weight-space-repair.md`.

- **Where it runs:** VPS only, from 2026-11-05. CPU is enough for every step (no GPU).
- **Plan:** `docs/exec-plans/active/2026-11-05-pilot.md`.

Status: Step 1 settled 2026-11-05; next is the diagnosis (plan Task 2).
