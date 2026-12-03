# Fixed 0.5/0.5 projected OOF ensemble

One fixed weighting of the audited798 prior critic and actual802 primary critic. No fitting, optimizer, alternative weights, GPU, or evaluation outcomes. Each observation uses both networks' same hash-assigned held-out family fold. Projection is applied independently before averaging.

## Actual802 diagnostic evidence

- Shared798 macroMAE0.06861844 versus prior0.06731409: +1.94%, within the unchanged2% bound.
- Shared failed-terminal MAE/bias0.17224266 versus0.17087308: +0.80%.
- T1 normal552/600 using OLD R1 calibration frames only: explicitly diagnostic, not latest-policy acceptance.
- Latest pilot calibration: T4 161/516,T5 167/417,T6 88/219; no full-cohort claim.
- Both networks' family-exclusion membership verified for all802 rows:1,604 checks. Primary802 and prior shared798 prediction reconstruction errors exactly0.
- All legal support and failed-full-H terminal-negative checks pass. Full802-population error0.06909740 versus train-fold constant0.17079572.

Scientific diagnostic output: `serialization-recovery/{comparison.json,verification.json,run.log,diagnostic-predictions.npz}`. The first execution had a NumPy bool JSON serialization error; original log/prereg/code were retained. Only the bool conversion was corrected for the identical deterministic computation, with no weight/gate search.

## Full-only production contract

New `code/round2_value_ensemble.py` accepts explicit `--production --cohort ... --repairs ...`. Publication requires primary `passed=false` AND `checks.full_cohort=true`, completed numeric checkpoint evidence, all50 authoritative latest4030–4034 parents, independently bound audited repairs, unchanged common798/tail gates, latest-only T1 support, all-task class floors, legal support/terminal guarantees, and at least2% improvement over primary training-fold constants.

Outputs on success only: `value-labels.npz`, `value-report.json`, `verification.json`; `fit-receipt.json` always exists. The standard report binds its own receipt and remains `selection_eligible=false`, requiring root's immutable train-only fallback selection. Diagnostic old-R1 calibration is never used for production labels or production T1 acceptance. Primary passing artifacts can never activate this fallback.

Actual802 invocation with `--production` correctly declines and writes `passed=false`, `checks.full_cohort=false`, no actor pair: `full-only-contract-smoke/`. Three synthetic publication-gate/convex-support tests pass, including missing/full-cohort and operational-failure rejection. Compilation/F,E9 lint pass. Real complete-cohort publication is intentionally unexecuted until authorized data exist.

All prior diagnostic and sealed primary modules/artifacts remain unchanged.
