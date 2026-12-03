# Prepared only: R4 T4/4037 at original control 200

No pilot contract, simulator, motor command, registration, evaluation-result
read, or new training data was produced while preparing this directory. This
is a separate future physical experiment, **not an extension or bypass of the
old 4030 controller's ±2 mm / 0.1043366268 m admission calibration**. That old
source is pinned and unchanged and its recovery plan is never invoked here.

## Exact scope

- Only the existing R4 TRAIN4037 parent and its original t200 state, following
  the bit-exact original 200 actions/targets and all 201 pre-state/geometry rows.
  The complete existing 516-action no-takeover replay and source evidence are
  bound. The declared R4 identity is `66d76fd1…cef45`.
- Both **measured** named left finger joints must independently satisfy
  `0.040 <= -q_l1 <= 0.045` and `0.040 <= q_l2 <= 0.045`, in meters. Targets,
  grip bits, an average aperture, or a relaxed epsilon cannot substitute.
- The new distinct plan uses the unchanged 40°/40° `bar_grasp_frame` algebra
  and live-handle offset `[-.020, -.010, .010]`. No pose search or 4038 fallback.
- The original simulator, 516-control horizon, 15 Hz and original success
  latch remain unchanged. The immutable collector is reused through its
  explicit observation, detector and plan hooks. No post-takeover reset.

## Grounded runtime measurements and fail-closed guards

The pinned `sim_env.py` reads `robot.get_joint_positions()` in `get_q`, maps
`gripper_finger_l1/l2` by actual articulation DOF names, and sends 18-axis
absolute targets through the established `action` / `apply` loop. CPU checks
read the actual scene and confirm all required body/collider paths carry the
correct rigid-body/collision APIs, including the nine modeled drawer meshes.

The installed, matching PhysX `_physx.pyi` documents `actor0/actor1`,
`collider0/collider1`, impulse, and the contact-event subscription. Unlike the
historical body-only helper, this pilot retains the **exact collider path**.
During open approach any nonzero robot contact vetoes motion. While grasping,
only left finger mesh contact with the exact Drawer001 handle Collider1 is
permitted. Front-panel Collider4, palm, right-hand, self-contact, unknown body
or collider, nonfinite/malformed impulses, unavailable subscription or callback
errors fail closed. A body name containing `Drawer001` alone is not permission.

Measured and proposed command configurations are checked against the existing
left-hand/nine-drawer-mesh convex proxy (2 mm per-shape inflation). Closing may
intersect the designated handle only. Measured travel below the original
0.1112063676 m minus 2 mm, failed measured pregrasp, no pull progress, missing
aperture evidence, or any guard error enters **open measured-joint hold**.
There is no reverse move to a guessed safe pose. Hold replacement preserves
the original single finger-slew update rather than doubling the opening speed.
The post-control check includes the final control before a success latch.

These checks are deliberately conservative and may reject an otherwise useful
trial. They are **not** a full-scene continuous collision certificate or a
calibrated maximum gripping-force guarantee. Impulses are used as an exact
unexpected-contact veto; no unjustified numeric force threshold is invented.
Contacts during a 7-substep action are inspected before another control action,
not stopped retroactively. Static proxy meshes do not establish actual force
closure. Live header paths or API behavior differing from the grounded paths
disable motion rather than being normalized or guessed.

## Scientific and meter authorization

`science_gate` first checks the actual Round03 evaluation lock and processes.
Only after they are inactive can `round-03-evaluation/evaluate.py.audit_result`
be invoked; it must independently reproduce a complete **scientific** R5
development/confirmation rejection. Operational failure, a stopped tmux pane,
partial results, acceptance or timeout cannot authorize this pilot. It checks
inactivity again afterwards. Registration and execution both require the same
terminal evidence.

The physical entry additionally requires the exact fresh `runstage.bash`
command, live stage/meter ancestry, and inherited simulator-lock descriptor.
Existing resource limits remain in force. No unattended waiter is installed.

Read-only preparation check (does not read current outcomes):

```bash
bash agent-workflow/local/evidence/task-390-recap-iterations/round-03-analysis/r4-t4-clock-geometry/pilot-after-rejection/run.bash --check-inputs
```

The same wrapper **without arguments is the future actual execution command**,
not a readiness check. It must not be called during current R5 evaluation. It
will register a separate `pilot-contract.json`, run exactly one metered case,
then audit it; it refuses consumed/partial attempts. No 4038 substitution,
automatic retry, ingestion, retraining or promotion is included.

## Independent outcome checks

The child keeps immutable collector data plus `pilot-measurements.json`:
measured 18-axis state, true finger feedback, decoded force/collider records,
post-control samples and exact actually-applied controls. The audit rechecks
parent prefix, camera/state/Parquet/video joins, clock, terminal and first exact
admission. A claimed guarded success additionally requires independently
reproduced post-control contact/geometry checks without a latched abort.
An official success after a guard violation is not positive actor data here.
Even an accepted physical success is only a future TRAIN candidate, never a
behavioral evaluation or proof of model improvement.

## Validation limitations

CPU tests cover actual source/scene/parent evidence, exact unchanged input
admission, mocked independent sensor ranges, collider-specific force vetoes,
open hold, single finger slew, inactive-science gating and direct-launch refusal.
Mock observations are not physical evidence. The prepared runtime has **not**
been imported through Isaac, subscribed live, or exercised in the simulator.
Those checks occur only inside the future gated attempt; unavailable runtime
interfaces fail closed. Preparation cannot honestly claim a successful new
physical recovery.
