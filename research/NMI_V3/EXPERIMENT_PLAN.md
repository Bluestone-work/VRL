# V3 experiment plan

Status: Phase A and Phase B registered 2026-11-28 **before** the validation and test runs; Phase C
registered 2026-11-28 after its validation pilot and before its test run. Phases D–I are planned, not
run (see `ACCEPTANCE_REPORT.md`).

## Phase B: autonomous configuration with a fixed local controller

**Question.** Does the graph-based global layer, choosing N, release stations, allocation and release
schedule by itself, improve the four metrics over fixed configurations when the local controller is
held fixed?

**Fixed for every arm.** Local controller = pure pursuit + SettleGuard + wall SDF projection + spacing
shield (d_safe 2 mm) + release-aware TPG; image sensing with 1-step latency; patient-level variation
s = 0.75 (pulsatility only in the pulsatile regime); 8 dynamic obstacles; catheter model and release
candidates; n_max = 4; deadline 300 s from catheter insertion.

**Task sets** (`CONFIGURATION_RESULTS/tasks_*.json`, seeds disjoint from all earlier VRL sets)

| set | tasks | design | use |
|---|---:|---|---|
| validation | 45 | 15 territories × m ∈ {3,4,5}, pattern alternating, flow cycling | choose the best fixed N for the fixed-N baselines; nothing else |
| test (frozen) | 120 | 15 territories × m ∈ {2,3,4,5} × {dispersed, clustered}, flow cycling | all reported Phase B results; set hash `3882f0f2bba18e2d…` |

The 15 territories are the 9 RL-training anatomies, the 5 RL-holdout anatomies and the HCC portal tree.
For the global layer every territory is a known preoperative map; the train/holdout label matters only
for the later RL phases.

**Arms**

| arm | N | deployment | objective | search | purpose |
|---|---|---|---|---|---|
| fixedN_root | best fixed N from validation (root release) | all at the root | full J | local | conventional fixed configuration |
| fixedN_random | same N | random feasible release stations | full J | local | deployment ablation |
| fixedN_opt | best fixed N from validation (optimised release) | optimised | full J | local | isolates adaptive N |
| adaptiveN_root | ε-rule | all at the root | full J | local | isolates deployment optimisation |
| adaptiveN_opt_time | ε-rule | optimised | time only (T_free) | local | decoupled, interaction-unaware planning |
| **proposed** | ε-rule | optimised | full J | local | joint configuration and task planning |
| exact | ε-rule | optimised | full J | exact best-first | small-scale exact reference (all test tasks have m ≤ 5) |
| abl_euclid | ε-rule | optimised | full J, Euclidean allocation costs | local | w/o topology-aware assignment |
| abl_no_tpg | proposed configuration | optimised | full J | local | w/o temporal coordination (TPG off at execution) |

Fixed N is capped at m (a cluster without a target is not deployed).

**Pre-registered hypotheses** (test set, paired by base_task_hash; reference = fixedN_root)

| id | metric | hypothesis | minimal meaningful effect |
|---|---|---|---|
| H1 | success | proposed ≥ fixedN_root | +5 percentage points |
| H2 | T_last (deadline-scored) | proposed < fixedN_root | −10 s paired mean |
| H3 | conflict rate | proposed ≤ fixedN_root | −5 percentage points |
| H4 | safe_success | proposed ≥ fixedN_root | +5 percentage points |
| H5 | planner | local-search J within 5% of exact on ≥ 95% of tasks | — |

Verdicts: PASS if the 95% interval of the paired difference excludes zero in the hypothesised direction
and the point estimate reaches the minimal effect; FAIL if the interval excludes zero in the opposite
direction; otherwise INCONCLUSIVE. Secondary comparisons (each ablation against proposed) are reported
with the same intervals and are not used for verdicts.

**Statistics.** Paired differences per base task; 95% intervals from a two-level bootstrap (resample
territories, then tasks within territory; 10,000 replicates). Binary outcomes also get an exact McNemar
test. One execution per (task, arm): the local controller is deterministic given the task seed, so
repeated runs are identical; variability comes from tasks.

**Not tuned.** w_wait = 1, w_risk = 0.5, ε = 0.10 and all deployment parameters are fixed in
`configs/v3/assumptions.json` before the validation run. Sensitivity to these values is reported on
the validation set only.

## Phase C: temporal coordination at execution with a fixed configuration

Status: registered 2026-11-28 after the validation pilot (`COORDINATION_RESULTS/REPORT.md`) and
**before** the test run.

**Question.** Once the configuration is fixed, does the coordination layer (passage order plus the
in-corridor headway gate, with station keeping during holds) reduce spacing violations and conflicts
without costing success or mission time?

**Fixed for every arm.** Everything Phase B fixed, plus: the configuration of each task is taken from a
Phase B run and never re-planned; local controller = pure pursuit; hold mode = station keeping except in
the `tpg_zero_hold` ablation; d_safe = 2 mm, headway radius d_safe + 0.8 mm, headway hold cap 5 s.

**Task set (frozen).** The same 120 test base tasks as Phase B (set hash `3882f0f2bba18e2d…`), each run
under two configuration sources: `ordinary` = the proposed Phase B configuration (optimised release),
`shared` = the fixed root-release configuration (N = min(3, m)). The `crossing` source stays on the
validation set: it is a diagnostic condition built to stress the gate, not a clinical configuration.

**Arms** (coordination layer × hold mode; local controller identical). The proposed gate is
`marl/v3/coordination.py:HeadwayGate` with d_hold = d_safe + 0.8 mm, d_min = d_safe, cap 5 s,
give-up 20 s, escape `swap_then_exempt`, hysteresis `violation`, frozen from the pilot (v7).

| arm | passage order | headway gate | hold | purpose |
|---|---|---|---|---|
| none | — | — | zero | no coordination (spacing shield only) |
| tpg | offline release-aware TPG | — | station | reference |
| tpg_zero_hold | offline TPG | — | zero | isolates station keeping |
| stpg | switchable TPG, nominal, 2 s | — | station | published switching baseline (adapted) |
| ccbs | continuous-time precedence search | — | station | published precedence baseline (adapted) |
| proposed_no_headway | measured-progress switching, 1 s, 2 s hysteresis | — | station | isolates the headway gate |
| **proposed** | measured-progress switching | frozen gate (v7) | station | full coordination layer |
| abl_hw_instant | measured-progress switching | no engagement clock (`proposed:instant`) | station | isolates keeping an engagement across steps |
| abl_hw_swap_only | measured-progress switching | caps only swap, never give up (`proposed:swap_only`) | station | isolates the give-up escape |
| abl_hw_unbounded | measured-progress switching | no cap (`proposed:unbounded`) | station | the pilot v1 rule, kept to show the livelock on the test set |

**Pre-registered hypotheses** (per source, paired by `base_task_hash`, reference = `tpg`)

| id | metric | hypothesis | minimal meaningful effect |
|---|---|---|---|
| HC1 | tasks with an executed spacing violation | proposed < tpg | −5 percentage points |
| HC2 | spacing violation (pair·s) | proposed < tpg | −0.2 pair·s paired mean |
| HC3 | T_last (deadline-scored) | proposed not worse than tpg | upper 95% bound < +10 s |
| HC4 | success | proposed not worse than tpg | lower 95% bound > −5 percentage points |
| HC5 | hold drift (mm, proposed vs tpg_zero_hold), on tasks where both arms hold for ≥ 1 s (INCONCLUSIVE if fewer than 10 such tasks in a source) | station keeping < zero command | −0.1 mm |

Verdicts as in Phase B: for HC1, HC2 and HC5, PASS if the 95% interval of the paired difference excludes
zero in the hypothesised direction and the point estimate reaches the minimal effect; for the two
non-inferiority hypotheses HC3 and HC4, PASS if the interval stays inside the margin. The three
headway ablations and the two published baselines are reported with the same intervals and are not used
for verdicts.

**Statistics.** As Phase B: paired differences per base task against `tpg` within each source, 95%
two-level bootstrap intervals (territories, then tasks; 4,000 replicates), exact McNemar for binary
outcomes. One execution per (task, source, arm).

### Phase C addendum: re-freezing the headway escape rule (registered 2026-11-28, before the run)

The escape rule was chosen on the pilot's `crossing` source alone, which the frozen test run showed to
be more conservative than ordinary configurations need (`COORDINATION_RESULTS/TEST_REPORT.md`). The
reported Phase C results keep the arm that was registered; the rule used by Phases D-G is re-frozen
here on the **dev split** (seeds 3100000000+, 120 base tasks, disjoint from validation and test — the
test set has already been seen and cannot decide this).

**Run.** The four escape variants — `proposed` (cap → swap → give up after 20 s), `abl_hw_swap_only`,
`abl_hw_unbounded`, `abl_hw_instant` — on both configuration sources of the dev split, with the dev
configurations planned by the same Phase B planner (`ordinary` = proposed arm, `shared` = fixedN3_root).

**Outcome (run 2026-11-28, 1,200 executions, 0 errors; `COORDINATION_RESULTS/dev_escape_runs.jsonl`,
`dev_escape_selection.json`, `scripts/v3/select_headway_escape.py`).** `abl_hw_unbounded` fails the
deadlock guard on both sources (+2.5 pp each), which is the independent evidence that the 5 s cap is
needed. Of the three that pass, the summed violation is 0.333 pair·s for `abl_hw_swap_only`, 0.394 for
`proposed` and 1.081 for `abl_hw_instant`, so the rule selects **`proposed:swap_only`** — the cap hands
the right of way over and never gives up. Phases D-G run the coordination layer as
`coordination='proposed:swap_only'`; the Phase C results keep the arm that was registered for them, and
the kind `proposed` keeps its Phase C meaning so those runs stay reproducible.

**Selection rule, fixed before the numbers are seen.** Among variants that satisfy both guards on
**both** sources —

* success not worse than `tpg` by more than 2 percentage points, and
* tasks with a deadlock not worse than `tpg` by more than 2 percentage points,

pick the one with the lowest mean spacing violation (pair·s) summed over the two sources. Ties beyond
0.05 pair·s go to the variant with fewer hold robot-seconds. If no variant satisfies the guards, the
gate is reported as not usable by default and Phases D-G run with `tpg` as the coordination layer.

## Known limits of Phase B

* The local controller is the rule-based pursuit, so Phase B measures the global layer only.
* A TPG hold is a zero command, not station keeping: held clusters drift with flow (Phase C).
* The catheter does not interact with clusters, and its speed (2 mm/s) is an assumption.
* No magnetic interaction model: conflicts are distance-based (layer D not modelled).
