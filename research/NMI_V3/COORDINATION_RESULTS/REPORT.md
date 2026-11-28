# Phase C pilot: temporal coordination at execution (validation set only)

**Nothing here is a reported result.** This is the validation pilot that decides the Phase C arm set and
the design of the proposed coordinator before the frozen test run. 45 validation base tasks
(`../CONFIGURATION_RESULTS/tasks_validation.json`), configurations taken from Phase B and held fixed, so
only the coordination layer and the hold mode differ between arms. Local controller = pure pursuit +
SettleGuard + wall SDF projection + spacing shield (d_safe = 2 mm), 1-step image latency, variation
s = 0.75, 8 dynamic obstacles, deadline 300 s. Raw rows in this directory, one file per design
iteration; statistics from `scripts/v3/summarize_coordination.py` (two-level bootstrap, 4,000
replicates, paired by `base_task_hash`; reference arm = `tpg`).

## Two configuration sources

| source | configuration | from | conflict exposure |
|---|---|---|---|
| shared | fixed N = min(3, m), every cluster released at the root station | `../CONFIGURATION_RESULTS/validation_runs.jsonl`, arm `fixedN3_root` | the Phase B high-conflict condition (20% of tasks with an executed violation) |
| crossing | N = min(3, m) with release stations chosen to maximise shared route segments (`marl/v3/configuration.py:crossing_configuration`, built by `scripts/v3/build_crossing_configs.py`) | `crossing_configs_validation.jsonl` | built to be worse: 2.49 TPG conflict zones per task, 24% of tasks with a violation under `tpg` |

## Finding 1 — the TPG family is indistinguishable on these task sets

`tpg`, `stpg`, `ccbs` and `tpg_zero_hold` give identical success, safe success, last arrival, conflict
rate and violation seconds on both sources (every paired difference 0.0, except a 1.2 s time difference
for `none`). The reasons are measurable, not cosmetic:

* `stpg` (nominal switchable TPG, 2 s period) makes **0 switches per task**: no flip of an unentered
  zone's order ever lowers the nominal cost.
* `proposed_no_headway` (measured-progress switching, 1 s period, 2 s hysteresis) does switch — 0.56
  switches per task on crossing — and still changes no metric. It predicts a nominal deadlock in 6.1
  tasks per 45, which is what the switching reacts to, but execution outcomes are unchanged.
* The adapted `ccbs` finds **no feasible precedence set in 93% of crossing tasks** and falls back to the
  TPG order, so it is the TPG arm by construction. This is a limit of the adaptation (fixed routes,
  release offsets as source times, 300 s deadline as the feasibility bound), not evidence about CCBS.
* Station keeping during holds does what it should and nothing more: hold drift falls from 0.396 mm
  (zero command, the cluster drifts with the flow) to 0.049 mm, with no outcome change.

So on these configurations the passage-order layer is not where the remaining conflicts live. The only
mechanism in the pilot that changes outcomes is the in-corridor headway gate.

## Finding 2 — the unbounded headway rule (v1) livelocks on crossing configurations

`validation_pilot.jsonl`, arm `proposed` (recorded in the tables below as `hw_v1_unbounded`): success
64.4 → 26.7%, last arrival +67.9 s [+36.1, +102.7], 7 of 45 tasks deadlocked, 135 robot·s of holds per
task. Diagnosis on the worst task (renal_artery, 530 robot·s of holds, three clusters released from
station 35 at 19.5/22.5/25.5 s):

* every pair stays inside the hold radius d_safe + 0.8 = 2.8 mm for 96% of the episode (mean pair
  distance 2.26 mm), because all clusters leave the same release station — the "command points at the
  other cluster" test fires almost always rather than occasionally;
* the yield order is static, so the same cluster always loses: cluster 0 was held by cluster 1 for 2,656
  consecutive steps under the head-on rule (later release yields) and cluster 2 queued behind cluster 0
  under the depth rule, leaving one of three clusters moving;
* the TPG gate contributed **no** holds in that task: all 2,663 hold steps came from the headway rule.

## Finding 3 — what the headway rule needs, one iteration at a time

Each iteration changed one element and was run on both sources (45 tasks each, 90 executions per
iteration). Means over tasks; `tpg` is the reference arm. The selection criterion, fixed before the
iterations: **the frozen design must reduce executed spacing violations without costing success or
mission time against `tpg` on either source.**

| iteration | rule | file | source | success % | safe % | T_last s | conflict % | violation pair·s | deadlock % | hold robot·s | caps/task |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reference | `tpg` | `validation_pilot.jsonl` | shared | 62.2 | 37.8 | 183.7 | 20.0 | 0.45 | 0.0 | 0.0 | — |
| | | | crossing | 64.4 | 24.4 | 189.1 | 24.4 | 0.99 | 2.2 | 8.6 | — |
| v1 | hold whenever the command points at a close cluster (no bound, no chain rule) | `validation_pilot.jsonl` | shared | 60.0 | 44.4 | 184.2 | 0.0 | 0.00 | 2.2 | 26.4 | — |
| | | | crossing | **26.7** | 11.1 | **257.0** | 13.3 | 0.52 | **15.6** | 135.3 | — |
| v2/v3 | + closing test, + chain rule, 5 s cap releasing (v2) or swapping (v3) the pair | `..._headway_v2/v3.jsonl` | shared | 60.0 | 42.2 | 183.9 | 8.9 | 1.33 | 0.0 | 11.8 | 0.0 |
| | | | crossing | 62.2 | 26.7 | 189.5 | 11.1 | 0.23 | 4.4 | 28.3 | 0.0 |
| v4 | + in-violation band (hold unconditionally inside d_safe) | `..._headway_v4.jsonl` | shared | 60.0 | 42.2 | 183.9 | 8.9 | 1.33 | 0.0 | 11.8 | 0.0 |
| | | | crossing | 62.2 | 26.7 | 189.9 | 11.1 | 0.30 | 4.4 | 28.7 | 0.0 |
| v5/v6 | + engagement clock kept (so the 5 s cap and the swap actually fire) | `..._headway_v5/v6.jsonl` | shared | 60.0 | 44.4 | 184.2 | 4.4 | **0.02** | 0.0 | 23.7 | 5.2 |
| | | | crossing | **55.6** | 22.2 | **198.6** | 13.3 | 1.33 | 4.4 | 57.3 | 20.3 |

Mechanisms, in the order the pilot exposed them:

1. **A hold needs a bound.** v1 holds the same cluster for the whole episode (Finding 2).
2. **A hold must not queue behind a held cluster.** The chain rule drops 3.3 (crossing) to 10.8
   (shared) candidate holds per task; without it the bound alone does not prevent a standing queue.
3. **Judging the closing rate every step is not enough.** v2–v4 release a hold as soon as the measured
   distance stops shrinking, which on the image estimate happens constantly: on the shared source
   violations rise from 0.45 (`tpg`) to 1.33 pair·s even though fewer tasks have any violation
   (20.0 → 8.9%). Keeping the engagement until the pair separates past d_hold fixes this
   (v5/v6: 0.02 pair·s, 4.4% of tasks).
4. **Swapping the right of way alone is not an escape.** In v5/v6 the 5 s cap fires 20.3 times per task
   on crossing configurations and the two clusters alternate holds until the deadline: 4 of the 45
   tasks that `tpg` completes now fail, with 47-276 caps each (renal_artery: 276). Holding is the wrong
   tool for a pair that cannot separate.
5. The band inside d_safe (v4) and the choice between releasing and swapping at the cap (v2 vs v3) make
   no difference on their own: v2 = v3 and v4 = v2/v3 on every metric of both sources.

## Finding 4 — the design frozen for the Phase C test (v7)

`validation_pilot_headway_v7.jsonl`, `marl/v3/coordination.py:HeadwayGate` with the defaults
`d_hold = d_safe + 0.8 mm`, `d_min = d_safe`, `max_hold_s = 5`, `exempt_s = 20`,
`escape = 'swap_then_exempt'`, `hysteresis = 'violation'`:

1. a pair engages inside d_hold when it is closing or already inside d_safe; an engagement that started
   in violation is kept until the pair separates past d_hold, an advisory one is re-judged each step;
2. the follower (later release for head-on pairs, otherwise the shallower cluster) is held only while
   its own command points at the other cluster;
3. a cluster that is itself held, or parked after its last delivery, never blocks a third cluster;
4. an engagement is capped at 5 s: the first cap hands the right of way to the held cluster, a second
   cap before the pair has separated leaves the pair ungated for 20 s (the spacing shield still acts).

| source | arm | success % | safe % | T_last s | conflict % | violation pair·s | deadlock % | hold robot·s | caps/task | give-ups/task |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| shared | tpg | 62.2 | 37.8 | 183.7 | 20.0 | 0.45 | 0.0 | 0.0 | — | — |
| shared | **proposed (v7)** | 62.2 | 44.4 | 182.7 | 4.4 | 0.04 | 0.0 | 12.1 | 1.1 | 0.6 |
| crossing | tpg | 64.4 | 24.4 | 189.1 | 24.4 | 0.99 | 2.2 | 8.6 | — | — |
| crossing | **proposed (v7)** | 62.2 | 26.7 | 188.7 | 11.1 | 0.46 | 4.4 | 21.9 | 3.6 | 1.7 |

Against the selection criterion: on both sources the executed conflict rate and the violation seconds
fall, mission time does not change (shared −1.0 s, crossing −0.4 s), and success moves by at most one
task (shared: one task gained, one lost; crossing: one lost). The two single-mechanism ablations that
the pilot keeps as registered arms bracket it: `abl_hw_instant` (no engagement clock, so no cap ever
fires) leaves 1.33 pair·s of violation on the shared source, and `abl_hw_swap_only` (caps that only ever
swap) loses 4 crossing tasks to alternating holds.

## What this pilot does not establish

* It is a 45-task validation set used for design decisions, not a result: the design was changed seven
  times against these numbers. Every Phase C claim has to come from the frozen 120-task test set.
* The `crossing` source is a diagnostic condition built to break the gate (`crossing_configuration`
  searches for configurations whose uncoordinated nominal plan violates d_safe for ≥ 2 s downstream).
  It is not what the Phase B planner produces: on the Phase B test set the proposed configurations had
  0 of 120 tasks with an executed violation, because release optimisation keeps the routes apart.
  Phase C therefore reports the `ordinary` and `shared` sources on the test set and keeps `crossing` as
  a validation-only stress test.
* The local controller is pure pursuit throughout; nothing here says how the coordination layer
  interacts with a learned local policy (Phases D-G).
* Station keeping during a hold uses the image estimate and a PI law with assumed gains; drift is
  measured against simulator truth (0.049 mm mean, 0.28 mm p90 in v2/v3) but there is no magnetic
  platform evidence that a cluster can be held in place at all (`../MAGNETIC_VALIDATION/PROTOCOL.md`).
## Paired differences for the frozen design (validation set, proposed − tpg)

Two-level bootstrap, 4,000 replicates, n = 45 per source; exact McNemar for binary outcomes
(`validation_pilot_summary.json`, produced from the combined pilot rows).

| metric | shared | crossing |
|---|---|---|
| success | +0.0 pp [−8.9, +8.9] (1 vs 1 discordant, p = 1.00) | −2.2 pp [−8.9, +0.0] (0 vs 1, p = 1.00) |
| safe (contact-free) success | +6.7 pp [−4.4, +22.2] (4 vs 1, p = 0.38) | +2.2 pp [+0.0, +8.9] (1 vs 0, p = 1.00) |
| T_last, deadline-scored | −1.0 s [−9.5, +8.4] | −0.4 s [−3.0, +1.3] |
| tasks with a violation | −15.6 pp [−31.1, −4.4] (0 vs 7, p = 0.016) | −13.3 pp [−26.7, −2.2] (0 vs 6, p = 0.031) |
| spacing violation (pair·s) | −0.42 [−0.89, −0.07] | −0.52 [−1.07, −0.12] |
| tasks with a lost cluster | −4.4 pp [−15.6, +6.7] | −4.4 pp [−13.3, +0.0] |

Hold drift under station keeping: 0.039 mm mean / 0.244 mm p90 (shared), 0.097 / 0.712 (crossing),
against 0.396 / 1.231 for the zero-command hold on the crossing source. On the shared source the TPG
gate never holds, so the zero-hold arm has no drift to compare — the station-keeping comparison is only
possible on tasks where both arms actually hold, which is why HC5 is restricted that way.

For the record, the two ablations against `tpg`: `abl_hw_instant` on the shared source leaves
+0.88 pair·s [−0.57, +4.46] of violation (no engagement clock), and `abl_hw_swap_only` on the crossing
source costs −8.9 pp success [−20.0, +0.0] and +9.5 s [−1.2, +29.1] (alternating holds).
