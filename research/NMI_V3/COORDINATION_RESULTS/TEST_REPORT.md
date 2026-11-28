# Phase C results: temporal coordination at execution with a fixed configuration

Frozen test set: the 120 Phase B base tasks (set hash `3882f0f2bba18e2d…`), each run under two
configuration sources and 10 coordination arms — 2,400 executions, 0 errors, commit `40363725`.
Configurations are taken from `../CONFIGURATION_RESULTS/test_runs.jsonl` and never re-planned:
`ordinary` = the proposed Phase B configuration (optimised release), `shared` = the fixed root-release
configuration (N = min(3, m)). Every arm: pure pursuit + SettleGuard + wall SDF projection + spacing
shield (d_safe = 2 mm), 1-step image latency, variation s = 0.75, 8 dynamic obstacles, deadline 300 s.
Arms, hypotheses and the frozen gate were registered in `../EXPERIMENT_PLAN.md` before this run; the
validation pilot behind the design is `REPORT.md`. Raw rows `test_runs.jsonl`, statistics
`test_summary.json` / `test_summary.txt`.

## Registered hypotheses (proposed − tpg, paired, n = 120 per source)

| id | metric | ordinary | verdict | shared | verdict |
|---|---|---|---|---|---|
| HC1 | tasks with a violation | +0.0 pp [+0.0, +0.0] | INCONCLUSIVE | −8.3 pp [−19.2, +2.5] | INCONCLUSIVE |
| HC2 | spacing violation (pair·s) | +0.00 [+0.00, +0.00] | INCONCLUSIVE | −0.63 [−3.31, +0.86] | INCONCLUSIVE |
| HC3 | T_last, margin +10 s | +1.4 s [+0.0, +4.5] | PASS | −3.7 s [−15.0, +5.3] | PASS |
| HC4 | success, margin −5 pp | −0.8 pp [−3.3, +0.0] | PASS | +0.8 pp [−4.2, +6.7] | PASS |
| HC5 | hold drift vs the zero-command hold | 6 eligible tasks | INCONCLUSIVE | 1 eligible task | INCONCLUSIVE |

**The coordination layer's benefit is not established on the frozen test set.** The two
non-inferiority hypotheses pass: the layer costs no mission time and no success. The two superiority
hypotheses are inconclusive, for two different reasons.

## Four metrics per arm (mean [95% two-level bootstrap interval])

### ordinary source — there is nothing to coordinate

| arm | success % | safe % | T_last s | tasks with conflict % | violation pair·s | hold robot·s | hold drift mm |
|---|---|---|---|---|---|---|---|
| none | 80.8 [69.2, 90.8] | 62.5 [45.8, 78.3] | 140.2 [109.8, 171.3] | 0.0 [0.0, 0.0] | 0.00 | 0.00 | — |
| tpg | 81.7 [70.0, 91.7] | 62.5 [45.8, 78.3] | 139.5 [109.2, 170.5] | 0.0 [0.0, 0.0] | 0.00 | 1.37 | 0.160 |
| tpg_zero_hold | 81.7 [70.0, 91.7] | 62.5 [45.8, 78.3] | 139.1 [108.6, 170.2] | 0.0 [0.0, 0.0] | 0.00 | 0.57 | 0.486 |
| stpg | 81.7 [70.0, 91.7] | 62.5 [45.8, 78.3] | 139.5 [109.2, 170.5] | 0.0 [0.0, 0.0] | 0.00 | 1.37 | 0.160 |
| ccbs | 81.7 [70.0, 91.7] | 62.5 [45.8, 78.3] | 139.5 [109.2, 170.7] | 0.0 [0.0, 0.0] | 0.00 | 1.69 | 0.166 |
| proposed_no_headway | 80.8 [69.2, 90.8] | 62.5 [45.8, 78.3] | 140.3 [109.8, 171.4] | 0.0 [0.0, 0.0] | 0.00 | 0.89 | 0.161 |
| **proposed** | 80.8 [69.2, 90.8] | 62.5 [45.8, 78.3] | 140.9 [110.3, 172.4] | 0.0 [0.0, 0.0] | 0.00 | 1.34 | 0.105 |
| abl_hw_instant | 80.8 [69.2, 90.8] | 62.5 [45.8, 78.3] | 140.8 [110.1, 172.2] | 0.0 [0.0, 0.0] | 0.00 | 1.04 | 0.087 |
| abl_hw_swap_only | 80.8 [69.2, 90.8] | 62.5 [45.8, 78.3] | 141.1 [110.5, 172.8] | 0.0 [0.0, 0.0] | 0.00 | 4.38 | 0.099 |
| abl_hw_unbounded | 80.8 [69.2, 90.8] | 62.5 [45.8, 78.3] | 141.1 [110.5, 172.8] | 0.0 [0.0, 0.0] | 0.00 | 4.44 | 0.107 |

Not one of the 120 tasks has an executed spacing violation under **any** arm, including `none`. On the
configurations the global layer chooses for itself, the execution-time coordination layer has no
conflict left to remove — it can only cost time (+1.4 s [0.0, +4.5] for the proposed gate, from 1.3
robot·s of holds). This is the Phase B finding (`abl_no_tpg`: 0/120 violations) measured directly
against nine coordination variants.

### shared source — only the headway gate acts

| arm | success % | safe % | T_last s | tasks with conflict % | violation pair·s | hold robot·s | hold drift mm |
|---|---|---|---|---|---|---|---|
| none | 58.3 [40.8, 75.8] | 42.5 [25.8, 60.0] | 193.8 [152.1, 233.7] | 20.8 [10.8, 31.7] | 1.69 [0.23, 4.78] | 0.00 | — |
| tpg | 58.3 [40.8, 75.8] | 42.5 [25.8, 60.0] | 193.8 [152.1, 233.7] | 20.8 [10.8, 31.7] | 1.69 [0.23, 4.78] | 2.30 | 0.517 |
| tpg_zero_hold | 58.3 [40.8, 75.8] | 42.5 [25.8, 60.0] | 193.8 [152.1, 233.7] | 20.8 [10.8, 31.7] | 1.69 [0.23, 4.78] | 0.13 | 0.653 |
| stpg | 58.3 [40.8, 75.8] | 42.5 [25.8, 60.0] | 193.8 [152.1, 233.7] | 20.8 [10.8, 31.7] | 1.69 [0.23, 4.78] | 0.00 | — |
| ccbs | 58.3 [40.8, 75.8] | 42.5 [25.8, 60.0] | 193.8 [152.1, 233.7] | 20.8 [10.8, 31.7] | 1.69 [0.23, 4.78] | 2.30 | 0.517 |
| proposed_no_headway | 58.3 [40.8, 75.8] | 42.5 [25.8, 60.0] | 193.8 [152.1, 233.7] | 20.8 [10.8, 31.7] | 1.69 [0.23, 4.78] | 0.00 | — |
| **proposed** | 59.2 [40.0, 78.3] | 45.8 [27.5, 65.0] | 190.1 [146.1, 232.5] | 12.5 [5.0, 20.8] | 1.06 [0.16, 2.54] | 10.88 | 0.041 |
| abl_hw_instant | 59.2 [40.0, 78.3] | 45.8 [27.5, 65.0] | 188.7 [145.2, 231.3] | 10.8 [3.3, 19.2] | 1.70 [0.15, 5.00] | 14.63 | 0.019 |
| abl_hw_swap_only | 59.2 [40.0, 78.3] | 45.8 [27.5, 65.0] | 189.5 [146.1, 232.1] | 9.2 [2.5, 16.7] | 0.75 [0.03, 2.28] | 28.03 | 0.041 |
| abl_hw_unbounded | 59.2 [40.0, 78.3] | 45.8 [27.5, 65.0] | 190.1 [146.4, 232.3] | 9.2 [2.5, 17.5] | 0.85 [0.05, 2.42] | 28.95 | 0.045 |

`none`, `tpg`, `tpg_zero_hold`, `stpg`, `ccbs` and `proposed_no_headway` are **identical on every
metric of all 120 tasks** (every paired difference exactly 0.0). The passage-order layer, switchable or
not, nominal or measured-progress, offline-optimal or not, changes nothing: when clusters are released
at the same station and share the trunk, the conflicts are not in front of a zone the TPG can gate.

## Why HC1 and HC2 are inconclusive on the shared source

The gate does reduce conflicts task by task: 5 tasks gain a violation and 15 lose one
(exact McNemar p = 0.041). The registered interval is nevertheless [−19.2, +2.5] pp, because it
resamples **territories first**: violations are concentrated in a few anatomies, so a bootstrap that
can drop those anatomies cannot exclude zero with 15 territories. The verdict rule uses that interval,
so HC1 stays INCONCLUSIVE. HC2 is worse: violation seconds are dominated by single tasks (the arm mean
of 1.69 pair·s has interval [0.23, 4.78]), and one outlier task moves the paired mean by more than the
registered 0.2 pair·s effect.

What this means for the paper: the hierarchy's measured contribution to spacing safety is the
**release-point optimisation of the global layer** (Phase B: 25/120 → 0/120 tasks with a violation),
not the execution-time coordination layer. The coordination layer is defensible as a safety mechanism
that costs nothing (HC3, HC4 PASS) and reduces conflicts under a conventional fixed configuration,
but on this test set it is not a demonstrated effect.

## The frozen escape rule is the weakest of the three headway variants here

Registered secondary comparisons against `tpg` on the shared source, conflict rate:

| arm | Δ conflict (pp) | McNemar | Δ violation (pair·s) | holds (robot·s) |
|---|---|---|---|---|
| proposed (cap → swap → give up after 20 s) | −8.3 [−19.2, +2.5] | p = 0.041 (5 vs 15) | −0.63 [−3.31, +0.86] | 10.9 |
| abl_hw_instant (no engagement clock) | −10.0 [−20.8, +0.8] | p = 0.017 (5 vs 17) | +0.01 [−3.48, +3.66] | 14.6 |
| abl_hw_swap_only (cap only ever swaps) | −11.7 [−22.5, −2.5] | p = 0.003 (3 vs 17) | −0.94 [−3.56, +0.57] | 28.0 |
| abl_hw_unbounded (no cap at all) | −11.7 [−21.7, −2.5] | p = 0.001 (2 vs 16) | −0.84 [−3.42, +0.68] | 29.0 |

The two aggressive variants reach the registered effect with intervals that exclude zero; the frozen
`proposed` arm does not. The give-up escape was added because the pilot's `crossing` source — a
diagnostic condition searched for maximum shared-route conflict — turned sustained holds into
livelocks (success 64 → 27% for the unbounded rule, 4 lost tasks for swap-only). On the test
configurations that failure mode barely appears: `abl_hw_unbounded` loses no success (59.2% for all
four headway arms) and deadlocks in 3% of tasks. So the pilot's stress condition drove the design to be
more conservative than these configurations need.

This is reported, not repaired: the arms were registered before the run and the proposed arm is what it
is. The next phase re-freezes the escape rule on both sources together, with the crossing condition as
a secondary criterion rather than a veto, and states the trade-off (deadlock risk under adversarial
configurations against conflict reduction under ordinary ones) before running.

## The escape rule re-frozen on an independent split

The addendum registered in `../EXPERIMENT_PLAN.md` re-decided the escape rule on the dev split (120
base tasks, seeds 3100000000+, set hash `550f6ceb0fbdc82d`, disjoint from validation and test), both
configuration sources, 1,200 executions, 0 errors.

| arm | ordinary: success / deadlock / violation | shared: success / deadlock / violation | violation sum | guards |
|---|---|---|---:|---|
| tpg (reference) | 80.0% / 1.7% / 0.28 | 60.8% / 0.0% / 0.62 | 0.90 | — |
| proposed (cap → swap → give up) | 80.8% / 1.7% / 0.00 | 62.5% / 0.0% / 0.39 | 0.394 | pass |
| abl_hw_instant | 80.8% / 1.7% / 0.00 | 60.8% / 0.0% / 1.08 | 1.081 | pass |
| **abl_hw_swap_only** | 80.8% / 1.7% / 0.00 | 61.7% / 0.0% / 0.33 | **0.333** | pass |
| abl_hw_unbounded | 80.8% / **4.2%** / 0.02 | 61.7% / **2.5%** / 0.42 | 0.442 | **fails deadlock on both** |

Two things follow. The hold cap is necessary: without it the deadlock rate rises by 2.5 percentage
points on both sources of a split that never informed the design. And the give-up step costs spacing
performance: `swap_only` keeps the same success and deadlock rate with less time in violation, which is
also what the frozen test set showed. Phases D-G therefore run `coordination='proposed:swap_only'`.
This does not change anything reported above: those arms were registered before the Phase C test run
and stand as they are.

## Negative and null results kept on record

* Switchable TPG (`stpg`), the adapted continuous-time precedence search (`ccbs`), measured-progress
  switching (`proposed_no_headway`) and no coordination at all (`none`) are indistinguishable from the
  offline TPG on all 240 (task, source) cells. The adapted CCBS additionally fell back to the TPG order
  in 93% of the pilot's crossing tasks; on the test set it never changes a metric.
* Station keeping during holds cannot be evaluated on this test set: only 6 (ordinary) and 1 (shared)
  tasks have both the proposed arm and the zero-hold arm holding for ≥ 1 s, below the registered
  threshold of 10. The drift numbers in the tables (0.041 mm under station keeping against 0.517 mm
  under the zero command on the shared source) are arm means over different task subsets, not a paired
  comparison, and do not support a claim.
* The coordination layer costs 1.3-10.9 robot·s of holding and up to +1.4 s of mission time; it never
  improved success beyond +0.8 pp [−4.2, +6.7].

## Limits

* Simulation only; no magnetic interaction model. Holds assume a cluster can be station-kept at all,
  which no platform data supports (`../MAGNETIC_VALIDATION/PROTOCOL.md`).
* The local controller is pure pursuit in every arm. How a learned local policy interacts with the gate
  is Phases D-G.
* `conflict` and `spacing_violation_pair_s` are distance-based (centre distance < d_safe = 2 mm); the
  2 mm figure is a registered assumption, not a measured interference threshold.
* One execution per (task, source, arm): the local controller is deterministic given the task seed, so
  variability comes from tasks, and the intervals are task-level only.
