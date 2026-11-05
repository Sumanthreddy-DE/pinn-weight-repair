# STATE — pinn-weight-repair

Type: project
Status: active
Last touched: 2026-11-05

<!-- Machine-maintained by /save-session Step 6b. Do not hand-edit rows or dates. -->
<!-- Set `Type: hub` if this folder only routes to sub-projects; hubs get their
     Last touched line bumped and nothing else. -->

## What

Pilot: can an LLM agent repair the thesis CSA PINN's G_eff failure by editing weights, no gradients, and does it hold out of sample. Runs on the VPS only from 2026-11-05.

## Doing

- VPS agent run: plan Task 2 (diagnose G failure) + Task 3 (harness, splits), dispatched 2026-11-05.

## Resume here

- 2026-11-05 — On the VPS: review the agent's Task 2/3 report (positive control 81.6/56.4, pytest, a/b/c tables), decide Gate 2, pick the weight-editing model for Task 4. Plan: `docs/exec-plans/active/2026-11-05-pilot.md`. Handoff: harness/sessions/pinn-weight-repair/2026-11-05-pilot-plan-step1-session.tmp

## Pipeline

- Ideas not started yet.

## Landmines

- Nothing known yet.

## Done

- 2026-11-05 — scaffolded via new-project-init.sh
- 2026-11-05 — Step 1 settled: MT bug does not explain the G gap; repair target = 175 oracle-reachable G failures (1da8e53)
- 2026-11-05 — subject vendored to `src/subject/`, README reframed, private remote created (5ba6a1c)
