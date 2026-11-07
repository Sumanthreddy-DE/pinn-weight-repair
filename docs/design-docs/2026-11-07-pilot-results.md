# CPU baselines and three JSON-only LLM weight-repair pilots

**Status:** done
**Last verified:** 2026-11-07

## Result

Under the frozen protocol, none of three LLM pilots improves held-out G over the
unchanged network. The available-data retrain is substantially stronger. This is a
negative pilot result, not a general impossibility claim about LLM weight repair.

## Frozen method

The immutable thesis checkpoint and source are in `src/subject/`; provenance md5s
are tested. Every arm is scored by `src/harness.py`: relative error strictly <5%
after EGIM reconstruction, invalid results count as failures. Splits: dev seed 7,
500; test seed 42, 500; OOD seed 11, 200. No held-out feedback was sent to the model
or used to tune any arm after final scoring.

B1: Adam lr=.001, full-batch dev only, relative squared reconstruction loss weighted
K=1.5/G=1, float32 network/float64 differentiable EGIM. Mandatory unchanged dev
score counts toward 50; stop at G>=.85 or three consecutive non-best-G scores.
Final cumulative state, no best-checkpoint selection. Stopped after five updates.

B2 (user-approved substitute for unavailable original training inputs): fresh
3×256 tanh network, cached normalization, 50k cached EGIM rows + 5k independently
sampled in-box three-layer configs, seed 20261106; equal row weights, no oracle
parameter supervision, same reconstruction loss, Adam lr=.001, batch 256, 500
epochs. Missing original edge/three-layer data and driver prevent exact thesis
reproduction. B2 changes recipe as well as coverage and spends far more compute.

LLM: requested `gpt-6-1-sol` via dlab; responses identify `gpt-6.1-sol`. Same prompt,
controller and max_tokens=4096, seeds 1/2/3; no temperature override. Provider seed
determinism is not guaranteed. Prompt SHA-256:
`32ef1c76e00a8f506e22efcf8c9c54b76d0191e012b6e68e5f9ff6c2890c26bc`.
Controller frozen at a167395 before paid requests. Model text can only request
read_weights, delta, or score from the existing broker. No shell, repository,
training cache, oracle labels, gradients, or held-out tools are exposed. Actual
model transcript contains only the fixed architecture/protocol prompt and broker
responses. Full prompt: `src/pilot.py`; plan: `docs/exec-plans/active/2026-11-07-pilot-controller.md`.

## Final scoring

All values are percentages; pp denotes percentage points. No pilot selected by test.

| Arm | Test G | Test K | Test both | OOD G | OOD K | OOD both | Test K change | K guardrail |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| B0 | 56.4 | 81.6 | 54.8 | 48.5 | 78.0 | 44.0 | 0.0 pp | pass |
| B1 | 57.6 | 76.2 | 53.0 | 49.0 | 66.0 | 41.5 | -5.4 pp | fail |
| B2 | 90.2 | 94.0 | 90.0 | 89.5 | 94.0 | 88.5 | +12.4 pp | pass |
| Pilot 1 | 55.8 | 81.6 | 54.2 | 49.5 | 78.0 | 44.5 | 0.0 pp | pass |
| Pilot 2 | 53.8 | 80.0 | 51.0 | 46.5 | 71.5 | 40.5 | -1.6 pp | pass |
| Pilot 3 | 49.0 | 70.8 | 42.6 | 44.0 | 60.0 | 35.5 | -10.8 pp | fail |

| Arm | Fixed G on 175 oracle-reachable failures | Broke original G passes | Final scalars changed / 134916 |
|---|---:|---:|---:|
| B0 | 0 | 0 | 0 |
| B1 | 30 | 25 | 134659 (99.8095%) |
| B2 | 167 | 0 | 134916 (100%) |
| Pilot 1 | 1 | 4 | 1 (0.0007412%) |
| Pilot 2 | 11 | 24 | 1 (0.0007412%) |
| Pilot 3 | 17 | 54 | 1 (0.0007412%) |

Fixed-on-175 counts only the confirmed-reachable subset; other originally failing
cases can also become passing. Changed fraction compares final float32 values to
B0; it is not cumulative rows touched. Runs 2/3 touched two bias elements but
cancelled the mu_bar delta, leaving only alpha changed.

## What the repair model actually did

Every run: forced baseline, model-requested detailed score (unchanged), bias edit,
score, second bias edit, score. Four total scores, six model responses, stop reason
stagnation. The unchanged detailed score consumes one of the three stagnation slots.

- Seed 1: mu_bar bias +.05 then -.10; final net delta -.05.
- Seed 2: mu_bar bias +.03 then mu_bar -.03 and alpha -.03.
- Seed 3: mu_bar bias +.03 then mu_bar -.03 and alpha -.05.

No best-state rollback occurred. No retry, alternate model, post-test prompt change,
or fourth run was made. Independent per-config scoring confirms final exports.

## Runtime and cost

B0 three-split scoring .605 s. B1 training/dev scoring 5.834 s, final scoring .981 s.
B2 first five epochs 19.553 s, projected 32.59 min; actual training 1799.816 s
(30.00 min), setup 4.208 s, detached log `data/b2.log`.

| Run | Elapsed | Reported prompt tokens | Reported output tokens | Conservative debit |
|---|---:|---:|---:|---:|
| 1 | 30.436 s | 120196 | 157 | 96.09375 cr |
| 2 | 27.979 s | 120202 | 182 | 96.096 cr |
| 3 | 27.986 s | 120202 | 178 | 96.096 cr |
| Total | 86.401 s | 360600 | 517 | 288.28575 cr |

User supplied $10=10000 credits; rates/M tokens: input 200, cached 10, cache write
250, output 1000. No cache write requested. At uncached input/output rates, reported
usage estimates 72.637 credits ($0.072637); conservative reservation debited
288.28575 credits ($0.288286), below the total cap. This is not an invoice: provider
usage/rates are the source, and cached/hidden billing is not independently audited.
Input reservation uses serialized request bytes+4096 at cache-write price, plus
maximum output. Usage was present and within reservations on every call.

## Interpretation and limitations

The pilot does not support an advantage from this model/prompt under this strict
stagnation rule. The LLM tried only two edit attempts per run, mostly global biases;
it did not explore deep weights or localized corrections. No dev configurations
are exposed as a dedicated read tool; detailed scores provide errors/parameters,
not input features. This further limits region-specific diagnosis.

B1's frozen learning rate produced large oscillations; its weak result must not be
portrayed as the best gradient repair can do. B2 dominates but is not matched on
compute or an isolated coverage intervention. A future experiment would need a new
pre-registered protocol (e.g. free diagnostic baseline and a minimum edit budget),
without recycling these held-out observations into an unqualified confirmation.

## Artifacts and verification

`data/pilot-results.json` has all arm scores/counts; `scripts/score_pilots.py`
reconstructs them using final checkpoints. Each `data/pilot-N` has `.pt`, `.jsonl`
broker audit, `.model.jsonl` raw model responses/usage, `.run.json` metadata.
`data/pilots.log` records detached completion. API key remains outside the repo.
Tests include real Landlock broker isolation, budget bounds, JSON operation
filtering, fake-model integration, provenance, and baseline regressions.
