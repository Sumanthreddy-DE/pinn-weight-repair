# Task 6: frozen JSON-only pilot controller

**Status:** done
**Last verified:** 2026-11-07

## Design and authority

Implements Task 6 of `2026-11-05-pilot.md`. User approved execution with the current
dlab key/model and $10 = 10,000 credits total. Rates per million tokens: input 200,
cached input 10, cache write 250, output 1,000 credits. Never store the credential.
Use Python stdlib HTTPS directly, not an OpenCode child with shell/repo tools.
The model gets the broker's three JSON operations only, not controller tools,
source files, baseline results, oracle labels, or held-out feedback.

## Frozen experiment

- Model `gpt-6-1-sol`, endpoint `https://api.dlabkeys.com/v1/chat/completions`.
- Seeds 1, 2, 3; identical prompt and settings; max output 4096 tokens; 100 turns.
- Plain JSON responses: exactly one read_weights, delta, or score request per turn.
- Controller forces unchanged baseline first; existing sandbox owns the 50-score,
  G>=0.85, three-stale stop rules. Final cumulative checkpoint, no rollback.
- Input token reservation: serialized request UTF-8 byte count plus 4096 overhead,
  at 250 credits/M (includes conservative cache-write rate); output reserve at
  1000 credits/M. Charge this conservative reserve, even on HTTP/parse failure;
  never retry automatically. This bounds estimated expenditure rather than claiming
  a provider-side dollar limit; provider token accounting must be present and below
  the reserved bound or all subsequent paid calls stop.
- Equal allocation 3333 credits per run; total <=9999 credits. No cache-write request.
- Broker/audit/model transcript under `data/`, exclusive paths. Transcript records
  raw response/usage, request settings and conservative credit debit, no headers/key.
- Score final checkpoints outside agent transport, with no later tuning. Report test
  G/K/both, OOD, K regression, fixed-on-175, broken original G passes, scalar fraction
  changed, elapsed time and reported usage/conservative charged credits.

## Tasks / checks

- [x] 1. Tests first: budget refuses oversized calls; HTTP failure retains debit;
  missing/oversized usage fails closed; reject non-tool JSON. Implement
  `src/pilot.py` with injectable transport and JSON-only broker controller.
- [x] 2. Exercise real broker with deterministic fake responses (zero paid requests),
  confirm baseline, stagnation, export and no forbidden operation forwarding.
  Run pytest, lint, diff check; commit controller before any paid run.
- [x] 3. Launch all three runs detached with `data/pilots.log`; audit logs exclusive.
  Freeze prompt hash in run records. No implementation changes between runs.
- [x] 4. Trusted final scoring into `data/pilot-results.json`; write comparison in
  existing `docs/design-docs/` and update index and main plan. Verify and commit.

## Review focus

Unknown billing, provider errors, malformed model output, tool rejection loops,
and accidental held-out feedback must halt or remain bounded, never trigger retries,
alternate models, arbitrary execution, or checkpoint selection.

## Ledger

- Final verification: 17 tests passed in 31.47 s, architecture lint PASS, diff
  whitespace clean. Credential-value scan over src/scripts/tests/data/docs clean.
  All three prompt hashes identical and conservative debit below 10000 credits.
  Author self-review only; no independent reviewer requested. No subject edits.

- Three frozen paid runs completed, no retry or provider failure. Conservative
  total debit 288.28575 credits; reported usage 360600 input / 517 output tokens.
  Final scoring after all runs, no feedback: negative result in all three vs B0.
  Write-up and design-doc index updated. Corrected early commentary: runs 2/3 also
  touched alpha, with mu_bar changes cancelling in final state.

- Controller tests failed first (3 missing-implementation assertions), then passed
  with a real confined broker and deterministic fake model. Full suite 17 passed in
  31.60 s; architecture lint PASS; whitespace clean. No paid request made yet.

- Preflight: Task 5 integrated into local main at dd1abef; branch pilot-runs clean.
  Broker consumes only JSON requests and exports on EOF. No agent-shell interface.
- Ruling: use conservative credit debits rather than cached-token discounts because
  billing semantics are not machine-verifiable. Cost: fewer permitted model turns.
- Ruling: cap at 100 model turns to bound read/rejection loops (sandbox caps scores,
  not reads). A run stopped by turn/credit cap is reported truncated, not converged.
