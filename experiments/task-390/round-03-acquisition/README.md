# Round03: fresh TRAIN parents from frozen R4

This bounded lane collects **50 autonomous physical simulator episodes** only:
T1–T10 × seeds 4035–4039, original scenes, horizons, 15 Hz and 50-action clock.
It does not correct failures, fit a critic, train an actor, promote R4, or upload.
Both original successes and failures remain data with their original labels.

## Gate and custody

Before registration and before each stage, `acquire.py` independently re-audits
the complete 120-trial R4/R1/B0 development screen, all 30 bound receipt trees,
meter commands and seed fixtures using the unchanged Round02 verifier. Only
that **scientific rejection** opens this lane; a missing/operational/active run
does not. R4's exact model and evaluation tree are pinned in code. Original
execution wrappers and their existing source/scene seals are checked and frozen
in the new registration. A fresh input-declaration and physical-directory scan
rejects another reservation/use of 4035–4039. Official per-case outcomes do not
select tasks, seeds, controllers, or training parameters.

The registration and per-task intents are written **before** any new simulator
actions. `runstage.bash` retains the existing shared GPU lock, 15,000 MiB maximum
sampled summed memory cap and 18 GB disk prerequisite. The stock collector's
private completion receipt is required. Per-task audits check exact policy,
task/seed/horizon, original source/success semantics, action-clock, source hashes,
numerical LeRobot/execution agreement, endpoint and every saved artifact hash.

## Commands (workspace root)

Read-only production preflight, no registration or trial:

```bash
bash agent-workflow/local/evidence/task-390-recap-iterations/round-03-acquisition/run.bash --check-only
```

Explicit execution, once the leader chooses this TRAIN lane:

```bash
bash agent-workflow/local/evidence/task-390-recap-iterations/round-03-acquisition/run.bash
```

The wrapper registers once, re-audits sealed completed task groups on resume,
executes only untouched task groups sequentially and seals `full-train-cohort.json`.
It will **not** overwrite or replay an interrupted `.pending`, unsealed intent,
or existing meter log. A completed physical group whose process finished before
its audit can be sealed only with explicit `acquire.py audit Tn` in the same lab
environment after all original artifacts and matching completed meter validate;
then the wrapper may resume. Incomplete groups require a separately reviewed
recovery approach; this code provides no delete/retry escape hatch.

CPU unit tests:

```bash
python3 -B -m unittest discover \
  -s agent-workflow/local/evidence/task-390-recap-iterations/round-03-acquisition \
  -p 'test_*.py' -v
bash -n agent-workflow/local/evidence/task-390-recap-iterations/round-03-acquisition/run.bash
```

The implementation task has intentionally **not registered or launched** this
lane. Production preflight is read-only; tests create isolated temporary fixtures.
