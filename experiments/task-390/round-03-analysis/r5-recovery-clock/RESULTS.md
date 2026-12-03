# R5 vs R4: matched TRAIN recovery-clock diagnostic

All 23 verified newest TRAIN repairs, 9,111 actual teacher controls, seven tasks. Frozen positive-text R4/R5, two shared fixed-noise draws per actual observation, exact fork and preceding original 50-control query: 184 CPU predictions. No GPU, simulator, optimizer, official per-case evaluation, or weight/threshold tuning.

## Task-macro results

| Query/window | R4 teacher arm RMSE | R5 teacher arm RMSE | R5−R4 | R4/R5 teacher grip mismatch |
|---|---:|---:|---:|---:|
| at_fork:first25 | 0.101701909 | 0.101544658 | -0.000157251 | 0.428000 / 0.428286 |
| at_fork:full50 | 0.205471858 | 0.205450077 | -0.000021780 | 0.412190 / 0.413095 |
| at_fork:shared | 0.090447706 | 0.090750804 | +0.000303098 | 0.428571 / 0.428571 |
| at_fork:teacher_residual | 0.205471858 | 0.205450077 | -0.000021780 | 0.412190 / 0.413095 |
| preceding_50_grid:first25 | 0.036701955 | 0.037053426 | +0.000351471 | 0.060929 / 0.061143 |
| preceding_50_grid:full50 | 0.081541727 | 0.081619222 | +0.000077495 | 0.198798 / 0.198905 |
| preceding_50_grid:shared | 0.083259273 | 0.083315737 | +0.000056464 | 0.428571 / 0.428571 |
| preceding_50_grid:teacher_residual | 0.102909015 | 0.102840376 | -0.000068638 | 0.428571 / 0.428571 |

## Interpretation and boundary

The pre-bound primary preceding-grid shared postfork teacher-arm error is slightly worse for R5 (+0.000056464 rad). Full residual teacher-only arm error is slightly better (−0.000068638 rad). At-fork first25 is slightly better (−0.000157251 rad). These mixed, very small action-error differences do not establish recovery improvement or closed-loop success.

Zero of 23 physical takeovers lie on the original 50-control decision grid. Therefore exact-fork metrics are hypothetical immediate refreshes, not actions the stock queued policy can issue at that clock. The preceding query is genuine; shared uses min(25, 50 − fork offset), and teacher_residual uses all 50 − offset postfork controls. Full50/first25 preceding-query windows include any genuine unchanged parent prefix and are not pure recovery metrics. No subsequent recovery-continuation query is sampled: after the fork the teacher and failed-parent states diverge.

All branches are R5 TRAIN corpus data; this is not unseen behavior or a promotion gate. Arms use absolute first14 coordinates; grips use the simulator strict >0.5 threshold separately. Per-task and per-window teacher/failed-parent errors and parent-teacher baseline are retained in audit.json; independent-metrics.json contains 736 rederived window rows.

## Verification

- `run.bash bind`: verified all source hashes, TRAIN scope, failed R4 parents, successful no-reset children, corpus membership, exactly 23 repairs / 9111 teacher controls, and actual frozen weights; immutable cases.json written before sampling.
- `run.bash sample`: 184 matched CPU predictions completed, source helper enforces equal replay prefixes, actual camera/state/episode indexes, actual decoded conditioning and output shapes.
- `run.bash audit`: all stored metrics independently recomputed against actual saved actions and teacher/parent tensors; hashes and complete numeric tensor key set checked.
- `test_probe.py`: five tests pass (syntax, perfect teacher, strict grip threshold, corrupt metric rejection, bound clocks/scope).
- Evidence is confined to this directory; original helpers and sealed models untouched.
