# Local layer: interaction-aware reinforcement learning (design; Phases D–G NOT RUN)

Nothing in this file is a result. It records what the audit found in the existing code and the
order in which the local layer will be built and tested.

## What the existing IPPO already has (audit)

* `scripts/train_sb3_ippo.py:535-576` `IPPOExtractor`: GRU over an 11-d motion/command history, CNN on a
  4×32×32 local image, route/map context, masked mean pooling over obstacle tracks **and over
  neighbours** (`peers`, `peer_valid`), candidate descriptors, optional zero-initialised flow branch.
  The neighbour encoder is already permutation-invariant and tolerates empty neighbour sets.
* The only reason a checkpoint is tied to one N is the observation-space shape
  (`peers: Box(..., (n, 8))`, `peer_valid: (n,)`, line 235). Padding both to n_max = 4 with
  `peer_valid = 0` makes one checkpoint executable for every N ≤ 4 with no architecture change.
* Frozen action-conditioned predictor checkpoints exist (`~/桌面/VRL_clean_20261101/checkpoints/predictor/predictor_s{0,1,2}.pt`,
  code `marl/dynamic_predictor.py`) but the IPPO used in v2 did not consume them; it used the online
  least-squares estimate (`ObservedMotion`). Their auxiliary accuracy on held-out data: flow magnitude
  r = 0.913, direction cosine 0.708 (`manuscript/PREDICTOR_AUX_20261101.md` in the clean copy).
* All RL training and the frozen RL evaluation forced zero image latency (CODE_AUDIT #3).

## Planned build order

| step | change | test that must pass before the next step |
|---|---|---|
| D1 | variable-size observation (pad to n_max, mask) | the same checkpoint runs on N = 1..4 V3 tasks; outputs for N = 3 equal the fixed-size model when the padding is masked |
| D2 | executor hook `local='rl'` in `marl/v3/execute.py` (same release gate, TPG, shield, wall projection) | pursuit-candidate-only policy reproduces the pursuit arm exactly on 10 tasks |
| D3 | training distribution from the Phase B planner (configurations of the proposed arm on the dev set, N = 1..4, latency 1–3 steps, variation s ≤ 1.0) | training scenes disjoint from validation/test base tasks (hash check) |
| D4 | candidate features from the frozen predictor ensemble: μ, σ of the 1 s displacement, predicted wall clearance, predicted distance to every neighbour, predicted route progress | predictor RMSE, calibration (coverage of μ ± 2σ) and inference time measured on held-out rollouts; ensemble compared with the LS estimate |
| D5 | interaction-aware reward term: −w_sep · max(0, 1 − d_ij/(1.5·d_safe))² per pair; unnecessary-wait penalty; weights fixed on the dev set | reward sensitivity on validation only |
| E | pilots: 3 seeds × small budget for full, w/o prediction, w/o σ, w/o neighbours, w/o interaction reward, w/o history, w/o randomisation, fixed-size | decide the final architecture from validation; record which variants are dropped and why |
| F | freeze algorithm, test set, budget (≥ 5 seeds) and minimal effects | written before Phase G |
| G | full comparison on V3 tasks with the same global configuration: pure pursuit, adaptive pursuit, conventional NMPC (to implement), PAC-NMPC, original IPPO, variable-size IPPO, MAPPO, graph-IPPO, proposed | four metrics, paired by base_task_hash and configuration_hash |

## Claims that are not allowed until Phase G

* that the learned policy beats PAC-NMPC or pure pursuit on any core metric;
* that prediction or uncertainty helps (requires D4 calibration and the E ablations);
* that one checkpoint generalises across N (requires D1 + G on N = 1..4).

The legacy result stands: on the v2 manifest IPPO equals pure pursuit in success and PAC-NMPC is better
on held-out anatomies (84 vs 80 of 100, less wall contact).

## Registered protocol for D3-D5 and E (2026-11-29, before any training run)

**Scenes and configurations.** Training uses the dev split only (120 base tasks, seeds 3100000000+,
set hash `550f6ceb0fbdc82d`) with the Phase B planner's `proposed` configuration for each task, so
N = 1..4 as the planner chose (N = 1 for 51 tasks, 2 for 28, 3 for 18, 4 for 4). The trainer refuses to
start if any training task hash appears in the validation or test sets
(`scripts/v3/train_local_rl.py --holdout-sets`). Per episode: image latency sampled from {1, 2, 3}
control steps, patient-level variation from [0.5, 1.0]. Coordination layer = `proposed:swap_only`, the
rule re-frozen on this same split (`EXPERIMENT_PLAN.md` Phase C addendum).

**Algorithm.** PPO on candidate selection every 5 control steps: clip 0.2, 4 epochs per iteration,
minibatch 256, lr 3e-4, entropy 0.01, value 0.5, grad-norm 0.5; duration-weighted GAE
(`marl.measured_marl.temporal_gae`, gamma 0.995 and lambda 0.95 per control step). The chosen command
passes the unchanged safety layer, and candidate 0 is the classical guarded pursuit command, so a
policy that always picks it reproduces the pursuit arm exactly (`tests/test_v3_local_rl.py`).

`no_randomisation` fixes the episode to the registered evaluation condition (latency 1 step,
variation 0.75) instead of sampling, so it isolates domain randomisation rather than the architecture.
The learning-rate sanity run `RL_RESULTS/sanity` predates the coordination flag in the trainer (it ran
with the Phase B default passage order, not `proposed:swap_only`); it is kept only as evidence that PPO
reduces the policy entropy and is not comparable with any arm.

**Pilot budget (Phase E).** 40 iterations x 12 episodes = 480 episodes per run, 3 seeds per variant,
eight variants: full, no_prediction, no_sigma, no_neighbours, no_interaction_reward, no_history,
no_randomisation, fixed_size. Training curves and the pilot decision are reported on the dev split; no
pilot number is a result.

**What the pilot decides, and the rule, fixed now.** A variant is carried to Phase F only if, over its
3 seeds in the last 5 iterations, it beats the pursuit arm on the same configurations in mean success
by at least 2 percentage points without raising the mean spacing violation. If no variant clears that
bar, Phase D-G report the negative result: candidate selection on top of the classical controller does
not improve the local layer, and the rule-based controller stays.

**D4 gate for the action-conditioned predictor.** The v2 predictor checkpoints are not reusable (their
input is the v2 observation; V3 needs 15 map/motion features plus the candidate command), so the
ensemble is trained on V3 dev rollouts. It is only wired into the policy if, on held-out dev rollouts,
the displacement RMSE is below that of the online least-squares estimate and the 2-sigma interval
covers 80-98% of outcomes; inference time per decision is reported either way.

## D4 result (2026-11-29): the action-conditioned predictor passes its gate on the second fit

18,060 samples from 40 dev rollouts (`RL_RESULTS/predictor/samples.npz`), collected with half the
decisions taking the classical command and half a random candidate so the data covers the action set.
Features come from the estimator only; the target is the realised displacement over the 0.5 s decision
horizon in the local frame (simulator truth, used as supervision). The split holds out 6 of 30 visited
tasks, so no held-out sample shares a task with training.

| fit | RMSE (mm) | MAE (mm) | 2-sigma coverage | sigma mean (mm) | inference per decision | gate |
|---|---:|---:|---:|---:|---:|---|
| online least squares (baseline) | 0.200 | 0.152 | 0.380 | — | — | — |
| ensemble, sigma from member spread | 0.140 | 0.110 | **0.067** | 0.016 | 0.07 ms | FAIL (coverage) |
| ensemble, learned variance (Gaussian NLL) | **0.139** | **0.109** | **0.890** | 0.100 | 0.07 ms | **PASS** |

Mean displacement over the horizon is 0.246 mm, so the learned uncertainty (0.100 mm) is the right order
and the member spread (0.016 mm) was not: three members agree with each other far more closely than
they agree with the outcome. Both fits are kept (`predictor_report_mse.json`,
`predictor_report.json`, `ensemble.pt`, `ensemble_nll.pt`); the pilots use
`ensemble_nll.pt` as the registered gate allows. The first measured inference time (73 ms) was thread
thrash from torch using every core inside one process; with one to four threads it is 0.07 ms.

## The bar for Phase E, and a protocol defect in the registered rule (2026-11-29)

`eval_local_rl.py` replays 120 episode draws (task, latency 1-3 steps, variation 0.5-1.0, seed) from
seed 11 for every arm (`RL_RESULTS/eval_baseline.jsonl`):

| arm | n | success | safe success | T_last (s) | violation (pair·s) | lost |
|---|---:|---:|---:|---:|---:|---:|
| pursuit | 120 | 82.5% | 62.5% | 135.7 | 0.000 | 6.7% |
| fixed0 (policy architecture, classical candidate only) | 120 | 82.5% | 62.5% | 135.7 | 0.000 | 6.7% |

Every paired difference is exactly zero, which confirms the D2 gate at scale: the classical controller
is a member of the action set, so any later difference comes from the policy's choices and not from the
wrapper. The registered bar is therefore success >= 84.5% with violation <= 0.000.

**Defect to report with the Phase E result.** The registered rule reads the *training* curves, which
come from an exploring policy (`mode='sample'`), and compares them with a deterministic controller. A
policy whose entropy is still near log K picks a non-classical candidate in eight of nine decisions, so
the rule is biased against the learned arm. The rule is applied as registered, and the greedy
evaluation of every trained checkpoint on the same 120 draws is reported beside it as the secondary,
architecture-level comparison. Which of the two a future phase should pre-register is itself a finding
of this pilot.

## Phase E at the registered budget: the budget, not the architecture, is what it measures (2026-11-29)

The `full` variant ran at the registered budget (40 iterations x 12 episodes, 3 seeds, ensemble
predictor, coordination `proposed:swap_only`): `RL_RESULTS/pilots/train_full_s{0,1,2}.jsonl`. Greedy
evaluation of the three checkpoints on the same 120 draws as the baseline
(`RL_RESULTS/eval_full.jsonl`):

| arm | success | safe success | T_last (s) | violation (pair·s) | lost |
|---|---:|---:|---:|---:|---:|
| pursuit | 82.5% | 62.5% | 135.7 | 0.000 | 6.7% |
| full, seed 0 | 58.3% | 50.0% | 178.6 | 0.005 | 10.8% |
| full, seed 1 | 52.5% | 47.5% | 188.7 | 0.000 | 11.7% |
| full, seed 2 | 57.5% | 49.2% | 180.5 | 0.003 | 12.5% |

The registered rule drops the variant (success 24-30 pp below the bar). The training logs say why, and
it is not the architecture:

* each iteration yields about 5,000 transitions, so the whole run is roughly 200,000 — small for a
  nine-way choice repeated every 0.5 s;
* policy entropy falls monotonically from log 9 = 2.197 to 1.47-1.62 and is **still falling** at the
  last iteration;
* the share of decisions taking the classical candidate rises from 0.11 (uniform) to 0.28-0.36 and is
  also still rising, which is the same direction as the v2 result (IPPO took the classical candidate in
  91.5% of steps);
* value loss stays at 3-5, so the critic is undertrained as well.

A policy that still takes a non-classical candidate in seven of ten decisions must lose success against
a controller that always takes the classical one. **The registered budget therefore measures the budget,
not the architecture**, and running the seven ablations at that budget would measure nothing about the
components they remove.

**Decision, recorded before the next run.** The ablation grid is suspended after `full` x 3 seeds and
one `no_prediction` seed (kept in `RL_RESULTS/pilots/`). A budget-sensitivity run follows first: the
`full` variant, 200 iterations x 12 episodes (2,400 episodes, about 1M transitions), seeds 0 and 1, in
`RL_RESULTS/budget/`. The pilot budget for the ablation grid is re-registered from its curve: the grid
runs at the smallest budget at which the greedy policy reaches the pursuit baseline, and if no budget
within reach does so, Phase D-G report that candidate selection on top of the classical controller does
not pay for itself at a feasible budget, with the entropy and candidate-share curves as the evidence.

## Budget sensitivity at 5x the pilot budget (2026-11-29): one seed gains 10 pp, both stay below pursuit

The `full` variant ran at 200 iterations x 12 episodes, seeds 0 and 1, `ensemble_nll.pt` predictor,
coordination `proposed:swap_only` (`RL_RESULTS/budget/train_full_s{0,1}.jsonl`, 200 iterations each,
0 errors, 3.2-4.3k transitions per iteration, about 800k per seed). Greedy evaluation of the final
checkpoints on the same 120 draws as the baseline (`RL_RESULTS/eval_budget_it200.jsonl`, 0 errors):

| arm | n | success | safe success | T_last (s) | violation (pair·s) | conflict | lost | wall contact (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pursuit | 120 | 82.5% | 62.5% | 135.7 | 0.000 | 0.0% | 6.7% | 7.1 |
| full, seed 0, it200 | 120 | 68.3% | 53.3% | 156.2 | 0.004 | 0.8% | 8.3% | 16.9 |
| full, seed 1, it200 | 120 | 50.8% | 47.5% | 193.4 | 0.000 | 0.0% | 6.7% | 3.9 |

Paired against pursuit on the same draws: seed 0 success −14.2 pp, safe success −9.2 pp, T_last +20.4 s,
wall contact +9.8 s; seed 1 success −31.7 pp, safe success −15.0 pp, T_last +57.6 s.

Trajectory of the greedy policy against the budget (same 120 draws throughout):

| budget | transitions (approx) | success | safe success | classical share in greedy eval |
|---|---:|---:|---:|---:|
| 40 iter x 12 ep, seeds 0/1/2 | 200k | 52.5-58.3% | 47.5-50.0% | 0.410-0.482 |
| 100 iter (seed 0, mid-run) | 400k | 62.5% | 50.8% | 0.500 |
| 200 iter, seed 0 | 800k | 68.3% | 53.3% | 0.539 |
| 200 iter, seed 1 | 800k | 50.8% | 47.5% | 0.399 |

**Both arms FAIL the registered bar** (success >= 84.5% with violation <= 0.000). The registered rule's
first branch — run the ablation grid at the smallest budget at which the greedy policy reaches the
pursuit baseline — is not satisfied at 5x the pilot budget.

What the curves say about the two readings of that failure:

* The 5x budget is not saturation. Seed 0 improves monotonically over the whole run (training-log
  success 0.650 → 0.771 over the last 20 iterations, safe success 0.375 → 0.633, T_last 171.9 → 133.3 s)
  and its entropy is still falling at the last iteration (log 9 = 2.197 → 0.679), as is seed 1's (0.708).
  Value loss is still 3.5-4.8. Nothing has converged.
* Seed variance now exceeds the budget effect. 5x bought seed 0 +10.0 pp (58.3 → 68.3%) and seed 1
  −1.7 pp (52.5 → 50.8%); seed 1's training success actually regressed mid-run (0.725 at it40-60 →
  0.454 at it140-160) while its classical share stalled at 0.399. Two seeds cannot separate a budget
  trend from a seed draw, and the registered grid assumed 3.
* The direction of learning is still "take the classical candidate more often" — 0.11 (uniform) → 0.40-0.54
  — which is the v2 finding again (IPPO took the classical candidate in 91.5% of steps). The best seed
  still overrides the classical command in 46% of decisions and pays for it in wall contact (16.9 s vs
  7.1 s) and arrival time (+20.4 s).

**Open decision, not taken here.** The alternative branch of the registered rule — report that candidate
selection on top of the classical controller does not pay for itself at a feasible budget — requires
"no budget within reach", and these two runs do not establish that: the curves are still moving in the
right direction and one seed gained 10 pp. The choice between one more budget step (e.g. 600 iterations
x 12 episodes, 3 seeds, about 2.4M transitions per seed, roughly 3.5 h per seed at the measured 21-27 s
per iteration) and closing D-G with the negative result is a budget decision, so it is left to the next
session rather than pre-empted here.

**Reproducibility defect found while reading the logs.** `scripts/v3/train_local_rl.py:189` overwrites a
single `policy_{variant}_s{seed}.pt` every iteration, so no intermediate checkpoint survives: the it100
row above was evaluated from a checkpoint that the same run later overwrote, and it cannot be reproduced
without retraining. Per-iteration (or every-k-iteration) archiving must be added before any further run,
or the budget curve cannot be re-measured.
