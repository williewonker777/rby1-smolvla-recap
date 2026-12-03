# Optional R3 TRAIN T7/4032 bowl-only pilot — REGISTERED, UNEXECUTED

Evidence: actual audited no-takeover replay, all1,254 original actions unchanged, top drawer opened from139 through end, bowl rise85.5499mm at384, inside never true. Existing measured stock-grid guard first matches450 (804 actions remain). At450 measured TCP=[0.460586,0.367309,1.131404]m, bowl=[0.448742,0.515528,0.753197]m, top-drawer travel0.194734m. No success inferred from these facts.

`registration.json` SHA256 `110851bf299f33bb4a16e42638b220673431f87c7fb2ccbf9bd9d07c61986db1` pins source, original R3 policy/trace, audited replay, observer and teacher. Pilot uses existing physics recorder and original success/horizon. Single separate trial only, no reset and no ingestion into frozen Round02 or evaluation. Any started attempt consumes the namespace, including failed or interrupted attempts.

## Bounded recovery contract

`recovery.py` starts at measured hands; opens left grip and raises it at fixed XY to1.15m. Measured clearance requires z>=1.135m and XY drift<=15mm. Bowl must remain within4mm of entry position and within5degrees of initial scene upright until grasp. Stock Oracle T7 latter-stage geometry is retained:30/-15degree tilted frame, near-rim grasp, lift, exposed-front drawer placement, release and T7_CLEAR retreat. No drawer pull or close command is present. Actual bowl lift>=55mm and hand distance<=130mm are required before carry. After place/release, original inside predicate and bowl center within25mm of computed rest are required before retreat. Each yielded motion checks opened and drawer travel within6mm of entry; violation holds measured pose to original horizon, not reset/retry.

Historical recorder has **no object orientation**. Therefore upright is NOT proven by CPU replay. New recorder observes bowl rotation relative to initial scene rotation every step, requires nine upright samples at450, and fails closed before takeover if absent/nonfinite/outside5degrees. Failure proof must also match all existing measured450 evidence exactly. This is conditional experimental readiness, not guaranteed entry eligibility.

Successful physical audit requires exact replay, genuine original outcome, real saved cameras/actions, measured lift/deposit evidence, upright entry evidence and recorded drawer preservation. The audit can reject a successful-looking trial whose extra proofs are absent; such data must not be trained positive.

## Run boundary (NOT executed)

Main official run must be terminal and independent read-only recomputation must verify genuine scientific development/confirmation rejection. Active, green, operational stall/failure, missing or conflicting terminal evidence block execution. Same existing metered runstage, fresh exact command, live meter/runstage ancestors and runstage-owned simulator lock required. No watcher or auto-run created.

Only after those prerequisites, with absolute E and D paths:

```sh
"$E/runstage.bash" repair-latest-t7-bowl-4032 sim ./run_python.sh "$D/pilot.py" run \
  --parent "$E/followup/next-behavior/autonomous/train/T7/seed-4032" --output "$D/repairs"
```

Future physical audit: lab `./run_python.sh -B "$D/pilot.py" audit` with project script paths. No retraining or publication code.

## Verification and limits

- `cpu-tests.log`:11/11 tests in lab CPU-only environment; also pass system Python. Actual1254 replay/source binding,450 guard, measured-condition rejection, entry geometry, lift/deposit helpers, mocked no-lift abort before carry/no drawer commands, terminal gate fail-closed cases.
- `readiness.json`: final source registration verified, AST parse and audit helper imports pass; official supervisor active; no official episode results read; no output/start marker.
- CPU validation **does not establish collision avoidance, stability, sufficient804-step budget, live orientation eligibility, successful pickup/deposit, or simulator-meter integration**. Existing Oracle geometry is a proposal, not safety certification. Actual contact forces are not a new CPU-proven bound; drawer preservation is monitored per observation, not guaranteed between physics observations.
- No GPU/Isaac launch, remote action, new episode, training, or changes to T9 or any sealed/running sources.

Tests: `PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s "$D" -p test_pilot.py -v`.
Verify preregistration: `PYTHONDONTWRITEBYTECODE=1 python3 -B "$D/pilot.py" verify`.
