# Reproduce V3 Phase A/B

```bash
PY=/home/wj/miniconda3/envs/v/bin/python
cd ~/桌面/vascular_marl_local.tar.
$PY -m pytest -q tests/test_v3_phase_ab.py

O=research/NMI_V3/CONFIGURATION_RESULTS
# task sets (deterministic; hashes must match the committed files)
$PY scripts/v3/build_task_sets.py --split validation --out $O/tasks_validation.json
$PY scripts/v3/build_task_sets.py --split test       --out $O/tasks_test.json

# validation sweep -> fixed-N selection
$PY scripts/v3/run_configuration_experiments.py --tasks $O/tasks_validation.json \
  --arms fixedN1_root,fixedN2_root,fixedN3_root,fixedN4_root,fixedN1_opt,fixedN2_opt,fixedN3_opt,fixedN4_opt,proposed \
  --out $O/validation_runs.jsonl --workers 16
$PY scripts/v3/analyze_configuration.py --runs $O/validation_runs.jsonl --out $O/validation_summary.json --reference fixedN3_root

# frozen test set (N = 3 from validation_selection.json)
$PY scripts/v3/run_configuration_experiments.py --tasks $O/tasks_test.json \
  --arms fixedN_root,fixedN_random,fixedN_opt,adaptiveN_root,adaptiveN_opt_time,proposed,exact,abl_euclid,abl_no_tpg \
  --fixed-n-root 3 --fixed-n-opt 3 --out $O/test_runs.jsonl --workers 18 --timeout 2400
$PY scripts/v3/analyze_configuration.py --runs $O/test_runs.jsonl --out $O/test_summary.json --reference fixedN_root

# planner-only sensitivity (validation set)
$PY scripts/v3/planner_sensitivity.py --tasks $O/tasks_validation.json --out $O/planner_sensitivity_validation.jsonl

# figure
$PY scripts/make_nmi_figures_v3.py --out research/figures/NMI_v3 --only fig2
```

The runner is resumable: it skips (base_task_hash, arm) pairs already present without an error.
Every row stores the git commit, `assumptions_version`, `base_task_hash` and `configuration_hash`.
Runtime on 18 worker processes: validation ≈ 35 min, test ≈ 2 h.

## Phase C validation pilot (design decisions; see COORDINATION_RESULTS/REPORT.md)

```bash
# high-conflict configuration source
python scripts/v3/build_crossing_configs.py --tasks research/NMI_V3/CONFIGURATION_RESULTS/tasks_validation.json \
  --out research/NMI_V3/COORDINATION_RESULTS/crossing_configs_validation.jsonl

# coordination arms on the root-release (shared) and crossing configuration sources
python scripts/v3/run_coordination_experiments.py --tasks research/NMI_V3/CONFIGURATION_RESULTS/tasks_validation.json \
  --phase-b-runs research/NMI_V3/CONFIGURATION_RESULTS/validation_runs.jsonl \
  --plan 'shared:tpg,tpg_zero_hold,proposed,proposed_no_headway' --source-arm shared=fixedN3_root \
  --out research/NMI_V3/COORDINATION_RESULTS/validation_pilot.jsonl
python scripts/v3/run_coordination_experiments.py --tasks research/NMI_V3/CONFIGURATION_RESULTS/tasks_validation.json \
  --phase-b-runs research/NMI_V3/COORDINATION_RESULTS/crossing_configs_validation.jsonl \
  --plan 'crossing:none,tpg,tpg_zero_hold,stpg,ccbs,proposed,proposed_no_headway' --source-arm crossing=crossing \
  --out research/NMI_V3/COORDINATION_RESULTS/validation_pilot.jsonl

python scripts/v3/summarize_coordination.py --runs <runs.jsonl> --out <summary.json> --reference tpg
```

`validation_pilot.jsonl` holds the first headway design (v1). The iterations are
`validation_pilot_headway_v{2..7}.jsonl`, arm `proposed` in each; v7 is the frozen design and equals
the current default. Iterations v2-v6 are reproducible through the gate flags (`marl/v3/coordination.py:build`):
v2/v3 = `proposed:one_band,instant`, v4 = `proposed:instant,swap_only`, v5 = `proposed:sticky,swap_only`,
v6 = `proposed:swap_only`. (With `instant` the engagement clock resets every step, so the cap never
fires and the escape flag makes no difference — v2 and v3 are the same run.) The v1 rule is **not**
reachable by flags: it predates the chain rule and the parked-blocker exclusion, which are
unconditional in the current gate. Its rows stay in `validation_pilot.jsonl` as the record, and
`proposed:unbounded` is the closest arm the current code can run (no cap, everything else on).

## Phase C frozen test run (results: COORDINATION_RESULTS/TEST_REPORT.md)

```bash
ARMS='none,tpg,tpg_zero_hold,stpg,ccbs,proposed_no_headway,proposed,abl_hw_instant,abl_hw_swap_only,abl_hw_unbounded'
python scripts/v3/run_coordination_experiments.py \
  --tasks research/NMI_V3/CONFIGURATION_RESULTS/tasks_test.json \
  --phase-b-runs research/NMI_V3/CONFIGURATION_RESULTS/test_runs.jsonl \
  --plan "ordinary:$ARMS;shared:$ARMS" \
  --out research/NMI_V3/COORDINATION_RESULTS/test_runs.jsonl --workers 16 --timeout 3600
python scripts/v3/summarize_coordination.py --runs research/NMI_V3/COORDINATION_RESULTS/test_runs.jsonl \
  --out research/NMI_V3/COORDINATION_RESULTS/test_summary.json --hyp
```

2,400 executions, 0 errors, commit 40363725, 16 workers, about 25 min wall time.
