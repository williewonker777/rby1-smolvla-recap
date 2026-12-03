# T4/4037 one-shot operational refusal audit

**Result: instrumentation semantics mismatch, not a demonstrated geometric or
physical repair failure. Trial remains consumed, incomplete and unusable. No
retry, source edit, registration or training is recommended for this trial.**

## Measured / recorded facts

The stage log and pending `error.json` agree: at pilot.py:339 the exact native
admission returned `different_original_states_or_applied_controls`. The preceding
check at lines 330–332 passed: states and physical diagnostic/context history
matched the original through t200. This does not mean all later physical safety
checks would pass; contact/clearance entry checks and recovery had not run.

Each pending camera directory has exactly frames 000000–000199 (200); no complete
execution.npz or manifest exists. The exception happened during observe_target,
before the base collector's failure_evidence/Oracle initialization. Before t200,
the new failure predicate cannot admit. Thus **zero teacher commands executed**,
by logged exception + pinned source control flow; there is no finalized command
telemetry claiming an independently completed physical audit. Prefix controls
0–199 were the replay branch. Runtime arrays were not persisted on exception.

## Exact CPU causal witness

`Runtime.apply` (pilot.py:294–306) reconstructs its 16D action ledger from applied
arm targets and **binary** `env.grip_open` flags. Admission compares this ledger
against original **raw continuous policy actions**, not merely simulator targets.
For example, original first gripper values are approximately [1.00031, .99444675]
where the reconstructed ledger has [1, 1].

`witness.py` extracts and executes only the actual AST of Runtime.apply, with a
no-physics stand-in, using the actual archived 200 policy actions and targets.
All **200 rows / 400 gripper values** differ, only columns 14 and 15. Arm values
and all 18D targets remain bit-exact. Actual admission.decision reproduces the
same refusal; feeding the original raw action ledger passes shape admission.
The latter uses explicitly SYNTHETIC signed finger values [-.043, .043], not
actual trial fingers and not a physical clearance/authorization claim.

This deterministically establishes a sufficient cause of the refusal. Because
live arrays were not saved, this audit cannot independently enumerate any other
live mismatch; it does not reinterpret the incomplete attempt as successful.

## Later TRAIN-only instrumentation recommendation (not implemented)

In a separately reviewed future collector, keep **three distinct ledgers**:
raw policy/source action, thresholded grip commands, actual 18D applied targets.
Capture the raw action at the collector's true action-selection boundary rather
than deriving it from actuator targets or pretending the expected source array
is an observed action. Verify each ledger against its own original semantics,
including continuous/clipped/slew-limited cases. Keep exact equality and original
prefix requirement; do not loosen tolerance or binarize the frozen policy data.
On refusal, persist diagnostic ledger lengths/hashes/first unequal field and
measured pre-state to a separately marked unusable error artifact.

CPU regression should replay the real 200 actions through the collector/action
boundary, including values above 1/below 0 and nonbinary gripper values, and
verify strict target equality plus rejection of genuinely changed targets.
This is an instrumentation correction proposal only, not authorization to alter
this immutable contract, resume pending data, use another T4 seed or retry.

## Verification and provenance

Run without simulator or GPU:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B \
  agent-workflow/local/evidence/task-390-recap-iterations/round-03-analysis/r4-t4-clock-geometry/pilot-after-rejection/operational-refusal-audit/witness.py
```

All witness assertions passed. `witness.json` records exact source/input SHA256,
including source matching the immutable pilot contract. Main pilot SHA256:
`cff0392d29a0b20a0becab9818e13d11ba2b82bed30a0f5f04891cc646ac7db2`.
Log SHA256:
`0b06e3162e03a99769856ef2bcbcacb7bdfab3ea0f708f4099b6184dd9d86eb9`.
No held-out outcomes, current acquisition or external systems were inspected.
Only this new audit directory was written.
