# Round03 baseline physical repair lane

Prepared only: this directory does not authorize a simulator launch by its
presence. The complete, independently re-audited 50-case R4 TRAIN acquisition
must exist first. No human control, reset after takeover, outcome relabeling,
automatic model training or promotion occurs here.

## Entry and execution

From the workspace root:

```bash
bash agent-workflow/local/evidence/task-390-recap-iterations/round-03-repairs/run.bash --check-only
bash agent-workflow/local/evidence/task-390-recap-iterations/round-03-repairs/run.bash
```

The first command is read-only and fails if the cohort is still incomplete.
The second explicitly creates the immutable `repair-contract.json`, then runs
at most one metered physical replay for every original failure among T1–T10,
seeds 4035–4039. Existing successful parents never get teachers. The existing
`runstage.bash` owns the shared simulator lock, 15,000 MiB actual device cap and
18 GB disk headroom. Each child additionally requires the live parent stage
and meter processes, registered command and inherited simulator-lock file
descriptor before creating its started receipt or loading a simulator.

`repair-contract.json` is deliberately a same-parent intervention contract,
not another independent seed-acquisition registration. That distinction keeps
the sealed acquisition's conservative seed-custody verifier usable. It binds
the full acquisition, 10 actual task receipts, sources, immutable output and
all 50 decisions; it does not allocate or relabel new autonomous seed slots.

## Unchanged behavior

The original `next-round/code/round2_repair.py` task recipes and separately
loaded collector modules are reused. Only the authorized R4 parent and evidence
paths differ. No T7/T9 grid pilot, new geometry, clock alignment, action
interpolation or relaxed guard is introduced. T5/T6 retain the original
earliest measured trigger and alternate-plan tie preference. An exact
autonomous action/target prefix must lead to the first measured failure proof.
The inherited state replay tolerance remains 0.05 with its actual maximum
reported; this is not described as zero error unless measured zero.

## Audit and downstream data

- Each `audits/Tn-seed.json` is independently reconstructed from the original
  parent, actual child, terminal cameras, encoded video frame counts and shapes,
  Parquet state/actions, ownership mask, first trigger, command and usage.
- Successful changed teacher: `disposition=actor_and_critic`.
- Failed changed teacher: `disposition=critic_only`, never positive actor data.
- No measured takeover: `disposition=excluded_no_takeover`, excluded entirely.
- `repair-index.json` seals every failed-parent decision, including true
  negatives. It can complete with zero corrections, but then
  `eligible_for_specialist=false`; no training is automatically started.
- `round2_corpus.child_record` input fields are preserved, with explicit new
  Round03 kinds, `scientific_scope=latest_policy_train_no_eval`, and
  `repair_registration_sha256`. Index keys include `latest_cohort_sha256` and
  `latest_repair_registration_sha256`, plus `records`, `complete`,
  `corrected_successes`, `failed_changed_teacher`, `excluded_no_takeover` and
  `valid_latest_behavior_rollouts=50`.

On interruption, an existing audit is re-audited and reused. Any unaudited
intent, started marker, partial directory or meter label refuses automatic
rerun or overwrite. If a simulator actually completed and only its audit was
interrupted, the leader can run `repair.py audit --task Tn --seed N` to seal the
existing artifacts; that operation cannot simulate. Operational repair of a
consumed attempt requires a separately reviewed contract, never deletion.

## CPU validation

Use the existing lab environment with `CUDA_VISIBLE_DEVICES=""` and the same
`PYTHONPATH` as `run.bash`, then `./run_python.sh -B -m unittest -v test_repair`.
The suite covers complete cohort boundaries, boolean outcomes, original success
exclusion, all three dispositions, exact stage commands and usage bounds,
fresh live-meter guards, partial refusal and preserved composite dispatch. It
also reads three real prior physical episodes (successful T3, failed T4,
zero-takeover T7) through the new full numeric/video audit and checks a real
T6 list-history trigger against its stored proof. These are read-only fixtures,
not substitutes for actual Round03 physical trials.
