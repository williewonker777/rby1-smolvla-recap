# Prospective native-grid T4 exact-prefix ledger

**Readiness: CPU interface verified; NOT integrated, registered or launch-ready.**
This is not a retry of the consumed T4/4037 pilot. No original source, contract,
pending child, acquisition, evaluation or data was edited. No outcome files,
simulator/GPU, tmux, hardware, training or remote operations were used.

## Interface and intended integration boundary

`ExactActionLedger` independently records (1) raw continuous policy action16,
(2) right/left boolean threshold decisions and (3) actual apply argument18.
It never constructs a captured action from expected arrays or binary commands.
Expected arrays enter only the strict `verify_prefix` comparison.

In a **separately reviewed future collector**, immediately after the existing
`if teacher is None: ... else: ...` action-selection block and before
`ds.add_frame`, call:

```python
ledger.selected(t, action, target,
                (env.grip_open['right'], env.grip_open['left']))
```

At that collector's actual apply boundary, replace only the direct callback
invocation with the following wrapper (the callback must remain the original
unchanged guarded apply chain, not an unguarded simulator function):

```python
ledger.apply(t, target,
             (env.grip_open['right'], env.grip_open['left']),
             original_guarded_apply)
```

The raw `action` above must be the actual collector local selected for this
control, never loaded anew from the expectation merely to satisfy the check.
All calls are sequence-checked. Target/flags changed between selection and apply
are rejected **before** callback; callback failure or target mutation permanently
poisons the ledger. Callback failure does not assert no physical side effect:
partial apply is UNKNOWN and must never be retried/resumed. Only callbacks that
return without mutation are recorded as completed; that is command-path evidence,
not proof of physical contact, force, progress or safety.

At native pre-action boundary200, verify 200 completed controls:

```python
raw, threshold_flags, actual_targets = ledger.verify_prefix(
    original_actions[:200], original_targets[:200], 200)
# Pass raw and actual_targets to existing exact admission. Preserve independent
# measured states/history, signed fingers, contacts, geometry and all gates.
```

No tolerances change. This interface neither authorizes teacher takeover nor
replaces any measured-finger, exact-contact, geometry, no-regression, open-hold,
scientific rejection, inactive-runtime, meter or lock check. No diagnostic-file
writer or launch wrapper is provided. Python integration remains trusted code;
this class cannot cryptographically prove its caller handed it actual locals.
The integration boundary therefore requires source review and source hashing.

## CPU evidence

Run:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s \
  agent-workflow/local/evidence/task-390-recap-iterations/round-04-analysis/native-grid-t4-ledger-preflight -v
```

**11 tests pass** (`tests.log`). Actual R4 TRAIN T4/4037 first200 source actions
and applied targets are SHA-bound. A test extracts and executes the actual pinned
base collector's replay-selection AST body against those arrays using a no-physics
stand-in, then captures its real local variables. All three ledgers match exactly.
The old binary reconstruction fails (400 unequal gripper values); altered raw
arm action, altered target, wrong flags, nonfinite/shape input, skipped/duplicate/
pending selection, callback mutation/failure and attempted reuse are rejected.
Synthetic threshold cases include >1, <0, exactly .5 and nearby values; no clipping.
AST parsing and compile checks are CPU-only; no physical observations are created.

## Future-use boundary / known unknowns

Leader review and actual absence of active Round04 runtime are required before
any separately registered future physical integration. Retain full scientific
rejection/inactivity/one-use registration gates and exact source/command hashes;
this directory has no gate implementation and no launch authorization. Never
resume the old .pending directory or change the consumed count. Thermal state,
live measured finger aperture, contact/clearance, dynamics and eventual physical
success remain unknown. The historical 200 controls are test evidence, not a
newly authorized repair case. Any later physical run needs its own independent
audit; there is no automatic ingestion or training.
