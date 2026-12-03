# R3/4030 state180 geometry revalidation and one isolated pilot

## CPU evidence
Reconstructed actual measured R3 arm/finger configuration at state180, actual
live handle[.638060059,.000005521,.987365794] and drawer travel.104336627m.
Repeated the same predetermined36-pose ranking, checking both open fingers,
palm and camera against9 drawer pieces. This is not an extension of the old
R1 neighborhood guard.

34 poses rejected for open-endpoint envelope intersection;2 survived.
Selected beta40/gamma40, live handle offset[-.020,-.010,+.010]m:
-Endpoint IK position error0.638mm,rotation error0.002127rad,
 joint-limit margin0.47149rad.
-All40 sampled approach poses clear at2mm inflation PER shape.
 Endpoint clears2mm but not3mm per shape, tied maximal tested margin among
 survivors. Selected+10mm height has higher joint margin than zero-height.
-Binary-close geometric samples: no contact at35mm opening, l2 handle contact
 at25mm, both fingers contact handle Collider1 by5mm. No panel/palm/camera
 intersection through closure. This is binary-close feasibility sampling,
 not a continuous-aperture public action.
-Approach estimate5.702s,336 actions/22.4s remain. Original horizon unchanged.

CPU proof latest-r3-grasp.py/json includes all alternatives, contact sets, path
samples, selected rule, exact R3 witness/execution hashes and script hash.

## Executable
NEW P/vla_lab/scripts/iter_recap_latest_drawer_repair.py
--parent E/followup/next-behavior/autonomous/train/T4/seed-4030
--output <NEW preregistered root>

Source validator hard-pins R3 policy, manifest, execution and terminal SHA via
the immutable diagnostic validator; additionally exact witness SHA is pinned.
Witness resolves under parent's followup/train-diagnostics location.
Standalone failure_evidence(history,contexts,task) retains the physical partial
release/stall certificate and restricts its registered boundary to180. Exact
recorded trace yields only[180]. This boundary filter alone cannot initiate
takeover. Original R3 prefix targets, runtime hashes, scene,516 horizon and
official outcome retained; pre-takeover state discrepancy threshold0.005.

NEW live geometry neighborhood centers on measured R3 state (2mm bounds).
Raw drawer-contact veto before close; finger contact allowed during binary
close/pull, but hand/camera actor contact and>2mm regression abort. Same bounded
reverse-to-prior-safe-pose behavior as physically verified prior V2.
Measured pregrasp tolerance5mm/.05rad. Actual outcome/targets/controller segments,
terminal observation and failure witnesses saved; no fake success labels.

## Validation and limits
3 focused CPU tests pass; real frozen source+witness validation passes;
all516 witness prefixes tested and only180 certified. Compile/lint/help pass.
No GPU/physics pilot run. Envelope overlap does not prove force closure;
sampled clearance is not continuous swept-volume proof, and non-gripper arm
links are outside this screen. Root must preregister one separate pilot.
