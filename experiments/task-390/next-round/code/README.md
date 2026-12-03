# Round-2 evaluator contract

`eval_round2.py` owns only an immutable next-candidate evaluation plan. It cannot
start Isaac/ROS simulation except through explicit `task --execute`, and it never
runs public evaluation. Root must first write the verified candidate-lineage
attestation described in the parent handoff.

The predeclaration reserves 9360–9363 for each task's 40-episode development
screen and 9500–9519 for each task's 200-episode confirmation. It scans existing
JSON seed metadata under the evidence root and fails on any collision. Each task
calls the existing evaluator with the unchanged horizon fixture, no video, 15 fps
(native evaluator), 50-action chunks, and `--n-action-steps 50`.

Development is selection-only. Confirmation uses seed-paired, task-stratified
10,000-replicate bootstrap confidence bounds: candidate vs R1 must be at least
+5 pp with lower bound >0; candidate vs B0 must be nonnegative with lower bound
>-5 pp. Only a passing confirmation creates `public-ready.json`; it does not run
or certify the canonical 500-episode public evaluation.

After root supplies the attestation and `predeclare` succeeds, the only execution
entrypoint is `eval_round2.py run --runner <E/runstage.bash> --workdir <P>`. It
sequentially performs 30 development jobs, then (only if development passes) 30
confirmation jobs, then (only if confirmation passes) 10 canonical public jobs.
Existing outputs are re-audited rather than overwritten. It records
`scientific-failure-development.json` or `scientific-failure-confirmation.json`
with exit code 10, phase-specific `operational-failure-*.json` with exit code 20,
or a non-promoting `completion.json`. `verify-result` re-audits one terminal
result without starting simulation.
