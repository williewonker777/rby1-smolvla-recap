# T6/4038 at native t150 — physical feeder DISABLED

Decision: `admission.json`. This folder contains a reproducible CPU screening,
**not a runnable physical pilot, registration, repair or successful sample**.
No official evaluation outcome was accessed. No simulator, GPU, training,
registration, retry or ingestion was performed. No frozen source was edited.

## Actual evidence

`preflight.exact_inputs()` checks the immutable measured analysis hash, original
TRAIN manifests, actual round-03 independent audit membership, execution hashes,
428-control exact original/replay equality, zero takeover and unchanged old
partial-slip refusal. This is seed 4038, t150, 15 Hz, horizon 428, 278 slots left.
The knob was closed/near and turned above .35 rad at t78; it subsequently fell
to zero, with the final 13 pre-state observations open and stable near zero.
This is not the old residual .10–.33 rad partial-slip family.

The source-derived fixed proposal is the old open/70 mm lift then original T6
vertical-nearest +/-Y, knob center +19 mm pose; no pose search. Static CPU FK and
convex geometry screening found 55 sampled ideal open-45 mm poses clear of the
stove subtree, maximum IK residual 0.984 mm / .00428 rad. Authored knob center
matches recorded center within 0.154 micrometres; recorded arm FK error is zero.
Endpoint closing proxy intersections are with knob_main only, but **intersections
are not evidence of safe force or effective grip**. The authored joint-axis
vector in JSON carries inherited USD scale (norm 1.51515); it is not a unit
measured axis. None of these observations certify a selected physical pose.

Nominal generator counts are 251 versus 278 remaining; the 199 actual teacher
controls of older successful partial-slip examples are not a full-release time
or dynamics guarantee. Additional safety dwell/tracking can exhaust the margin.

## Why execution remains disabled

Archived binary open status is not measured individual signed finger aperture.
The ideal sampled 45 mm proxy does not cover live servo tracking, the full
finger interval, swept turning clearance, other scene obstacles, arms or self
collision. Authored joint/body mapping and contact API fields are identifiable,
but the complete signed live angle/contact/no-regression guard and a verified
single-step measured open-hold integration are not established for this family.
No force or slip thresholds have been invented. See machine-readable gaps in
`admission.json`; do not interpret missing runtime code as an optional guard.

A future implementation must resolve those gaps and independently establish
actual R5 inactivity plus complete scientific rejection through the pinned
`round-03-evaluation/evaluate.py.audit_result` **before registration or start**.
It must preserve the exact original prefix/pre-state, gate, 15 Hz/horizon and
success test, use a distinct full-release guard, one named runstage with actual
meter/lock/ancestry, live measured observations and conservative stop/open hold.
No t200/other seed, alternate pose, partial retry, relabel or automatic ingestion.
Any later execution needs independent physical audit with all numeric/video
hashes. This folder offers no command that can bypass these requirements.

## Reproduce CPU checks

```bash
W=<WORKSPACE_ROOT>/agent-workflow/local/workspaces/task-387-rby1-smolvla-recap
E=<WORKSPACE_ROOT>/agent-workflow/local/evidence/task-390-recap-iterations
H=$E/round-03-analysis/r4-t6-full-release-grid/pilot-after-rejection
source "$W/lab-env.bash"
cd "$W/lightwheel_rby1_transfer"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$H:$E/followup/code:$E/code/train-lib:$E/code:$PWD/vla_lab/scripts:$PWD/scripts"
./run_python.sh -B -m unittest discover -s "$H" -p 'test_preflight.py' -v
./run_python.sh -B -c 'import preflight as p; assert p.static_screen() == p.load(p.HERE/"static-screen.json"); print("CPU exact reproduction OK")'
```

Fresh results: **6 tests passed**, full CPU static screen recomputed with exact
JSON equality (`tests.log`, `reproduction.log`). `preflight.py` standalone writes
its initial screen exclusively (`open("x")`); use the read-only comparison above
instead of trying to overwrite the existing evidence.
