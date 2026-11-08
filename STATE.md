# STATE — pinn-weight-repair

Type: project
Status: active
Last touched: 2026-11-08

<!-- Machine-maintained by /save-session Step 6b. Do not hand-edit rows or dates. -->
<!-- Set `Type: hub` if this folder only routes to sub-projects; hubs get their
     Last touched line bumped and nothing else. -->

## What

Pilot: can an LLM agent repair the thesis CSA PINN's G_eff failure by editing weights, no gradients, and does it hold out of sample. Runs on the VPS only from 2026-11-05.

## Doing

- Pilot and write-up complete; hand data to another agent for LinkedIn drafting. Canonical report: `docs/design-docs/2026-11-07-pilot-results.md` on `pilot-runs` (b891ca9). Task 5 is on local main (dd1abef); Task 6 integration remains housekeeping.

## Resume here

- 2026-11-08 — Give the LinkedIn agent `docs/design-docs/2026-11-07-pilot-results.md` and `data/pilot-results.json` from `pilot-runs`. Completed negative LLM result; B2 retrain strongest. No research approval outstanding; no further runs needed. Handoff: harness/sessions/pinn-weight-repair/2026-11-08-pilot-results-linkedin-handoff-session.tmp

- 2026-11-05 — On the VPS: start Task 5 CPU baselines with B0 unchanged-net scores; B2 adds samples near the 3-layer region and times five epochs first. Gate 2 accepted: no single cause, distribution shift leads. Before Task 6, freeze model/prompt/controller; agent gets JSON tools only, no shell/repo checkout. Handoff: harness/sessions/pinn-weight-repair/2026-11-05-harness-diagnosis-sandbox-session.tmp

- 2026-11-05 — On the VPS: review the agent's Task 2/3 report (positive control 81.6/56.4, pytest, a/b/c tables), decide Gate 2, pick the weight-editing model for Task 4. Plan: `docs/exec-plans/active/2026-11-05-pilot.md`. Handoff: harness/sessions/pinn-weight-repair/2026-11-05-pilot-plan-step1-session.tmp

## Pipeline

- Ideas not started yet.

## Landmines

- Nothing known yet.

## Done

- 2026-11-08 — CPU baselines complete (dd1abef, integrated local main); three frozen JSON-only LLM pilots and null-result write-up complete (a167395, b891ca9, pilot-runs). Test G: B0 56.4%, B1 57.6%, B2 90.2%, pilots 55.8%/53.8%/49.0%. Last verification: 17 tests passed, architecture lint PASS, subject unchanged. No push.

- 2026-11-05 — scaffolded via new-project-init.sh
- 2026-11-05 — Step 1 settled: MT bug does not explain the G gap; repair target = 175 oracle-reachable G failures (1da8e53)
- 2026-11-05 — subject vendored to `src/subject/`, README reframed, private remote created (5ba6a1c)
- 2026-11-05 — Frozen harness/splits and Gate 2 diagnosis merged (54235ff); accepted no single cause, distribution shift leads.
- 2026-11-05 — Dev-only Landlock sandbox/run protocol merged (52cf7a8), exact output-scoring/B2/isolation docs (cd619b0); main: 9 tests passed, architecture lint PASS; subject hashes unchanged.
