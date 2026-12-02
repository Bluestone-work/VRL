# Phase D/E results (local interaction-aware RL)

Protocol, gates and every verdict: `../LOCAL_INTERACTION_RL.md`. Phases F and G (ablation grid,
multi-seed comparison incl. PAC-NMPC) are NOT RUN — the grid is suspended pending the budget decision.

| path | content |
|---|---|
| `predictor/` | D4: action-conditioned ensemble, 18,060 samples from 40 dev rollouts. Learned-variance fit PASSES the gate (RMSE 0.139 mm, 2σ coverage 0.890, 0.07 ms/decision); the member-spread fit FAILS coverage (0.067). Both kept (`ensemble_nll.pt`, `ensemble.pt`). |
| `eval_baseline.jsonl` | D2 at scale: pursuit vs `fixed0` on 120 draws, every paired difference exactly 0. Baseline = 82.5% success, 62.5% safe success, T_last 135.7 s, violation 0. Registered bar: success ≥ 84.5%, violation ≤ 0. |
| `sanity/`, `pilots/` | Phase E at the registered budget (40 iter × 12 ep): `full` × 3 seeds + one `no_prediction` seed. FAIL (52.5-58.3%); diagnosed as budget-limited, not architectural. |
| `eval_full.jsonl` | Greedy evaluation of those three checkpoints on the baseline draws. |
| `budget/` | Budget sensitivity, 200 iter × 12 ep, seeds 0 and 1 (~800k transitions each). |
| `eval_budget_it200.jsonl` | Greedy evaluation of the final checkpoints: 68.3% (seed 0) and 50.8% (seed 1) vs pursuit 82.5%. Both FAIL the bar. |
| `eval_budget_it100.jsonl` | Seed 0 at mid-run (62.5%). **Not reproducible** — the trainer overwrote that checkpoint (`scripts/v3/train_local_rl.py:189`). |

No claim about RL performance is supported by anything here. The figure set (`VRL_NMI_figures_v4`) uses
the rule-based local controller throughout and is unaffected by these runs.
