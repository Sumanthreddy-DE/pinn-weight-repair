# pinn-weight-repair

Can an LLM agent repair a known failure in my master-thesis PINN by editing its weights
directly — no gradients — and does the repair hold on held-out configs?

- **Subject:** thesis PINN, `_archive/PINN-for-composite-interface-identification`
  (checkpoints `checkpoints/v2/pinn_best.pt`, `pinn_final.pt`). Copy, never edit the archive.
- **Candidate failure:** G_eff pass rate 56% vs K_eff 82% on the thesis's 500 random
  configs. Open question from the thesis STATE: does the two-step Mori-Tanaka bug in the
  training targets explain it? If yes, there is a known cause to repair against.
- **Baselines:** unchanged net · gradient fine-tune on the same diagnostic budget ·
  retrain on corrected targets.
- **Rules:** agent sees a dev set only; test configs never in its sandbox; fixed budget
  (3 pilot runs) + stop condition; a null result gets written up too.
- **Seed and source notes:** `../_ideas/weight-space-repair.md`.

Status: folder created 2026-11-05, nothing built yet.
