# Optional latest-policy T9 physical recovery pilot — REGISTERED, NOT EXECUTED

Scope is exactly failed R3 TRAIN T9/4034, not earlier R1/4028. The actual audited 1,044-action no-takeover replay reproduces original states, actions and motor targets exactly. The unchanged narrow empty-pick detector matches stock pre-action indices 100 and 150; the prospective trial must reproduce the complete measured proof at first decision 100. Index 100 alone never triggers recovery. T9/4032 remains ineligible.

`registration.json` binds original policy, trace, replay audit, transferred detector, recorder, old recovery teacher, meter and source hashes. Current registration SHA256: `d643350e56efe80d94785cedc1796787d66a30b586abcf4a80167acfc1adff89`.

`pilot.py` reuses the pinned teacher: open, measured clearance, observed bowl lift before carry/place, actual deposited bowl before drawer close. It preserves the original horizon and success predicates, all cameras, actual simulator actions, and no-reset intervention. A consumed start marker prevents a second trial even if the attempt fails. Failure is never relabeled success; the separate physical audit gates future actor-positive eligibility.

## Fail-closed execution boundary

No scheduler or watcher is launched. Run is prohibited while the official supervisor/evaluator is live. After it is terminal, the gate requires exactly one scientific rejection, recomputes audited development totals or paired confirmation criteria, and rejects green, operational, absent, conflicting or unreproducible outcomes. This uses read-only evaluator functions, not report-writing helpers. Only then can a fresh, exact existing `runstage.bash` command proceed; live meter and runstage ancestors and runstage's lock descriptor are required. The child process does not inherit descriptor 8 through the meter's subprocess call; the lock is correctly checked on its owning runstage ancestor.

Future single-trial invocation, **not run here**, with absolute E and D paths:

```sh
"$E/runstage.bash" repair-latest-t9-grid-4034 sim ./run_python.sh "$D/pilot.py" run \
  --parent "$E/followup/next-behavior/autonomous/train/T9/seed-4034" --output "$D/repairs"
```

Future audit: `./run_python.sh -B "$D/pilot.py" audit` in the lab environment with the existing project script paths. No automatic dataset ingestion or retraining is performed. This trial is permanently outside frozen Round02 training and official evaluation.

## CPU evidence and limitations

- `cpu-tests.log`: 10/10 unittest cases passed in the lab Python with CUDA disabled; system Python also passed.
- `readiness.json`: current registration verified, actual replay inspected, AST parsed, physical-audit helper imports passed, main supervisor active, no official episode results read, no trial started.
- No Isaac/GPU launch, remote operation, new successful episode, learned model, or physical recovery claim.
- The meter ancestry/lock path and future physical audit require integration validation on the permitted future metered trial. CPU helper tests do not prove teacher success.
- Initial unexecuted registration/readiness retained as `superseded-unexecuted-*-v1.json`: CPU review corrected lock ownership checking before final registration. Neither version was executed.

Tests: `python3 -B -m unittest discover -s "$D" -p test_pilot.py -v` with `PYTHONDONTWRITEBYTECODE=1` (or lab `./run_python.sh`). Verification: `python3 -B "$D/pilot.py" verify`.
