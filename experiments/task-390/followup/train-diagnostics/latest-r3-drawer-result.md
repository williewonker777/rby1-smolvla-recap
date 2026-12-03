# Latest R3 TRAIN T4/4030: insufficient pull, not retreat-only failure

## Actual measured trajectory
Exact diagnostic completed516 intervals. Travel first exceeds1mm at state99,
reaches0.104336627m at state146, and remains exactly there through terminal516.
Drawer contact reports occur only during actions71..144 (750 records).
The policy releases and retreats, rather than continuing to pull.

At state515 the left hand is41.40mm from its initial position and0.13845rad from
its initial orientation; right hand is1.96mm and0.00290rad from initial.
Both grippers are commanded open. Left TCP–handle distance is0.38051m.
This distance is NOT the exact original far predicate.

## Original predicate
vendor/original_predicates.py:190–218 normalizes joint position using limits.
check_T4 at273–274 requires normalized top-drawer opening>=0.5 AND
gripper_obj_far(...,th=0.4). The latter uses BOTH grippers against ALL drawer
articulation body COMs and contact-force conditions, not TCP–handle distance.

Same-scene authored joint limits are[0,0.229628563]m, yielding opening threshold
0.114814281m. Recorded peak/final opening is only0.454371292 normalized, short
by10.477655mm. Thus the opening component is false throughout: additional
retreat alone cannot solve this trajectory.
Runtime limits themselves were not logged in this diagnostic; OriginalSuccess
reads articulation limits, and this offline calculation uses its same authored
scene joint. No claim of exact far/force-component reconstruction is made.

## Applicability and comparison
The existing measured partial-release/stall detector first fires at180, leaving
336 actions (22.4s). This is a high-confidence actual failed-manipulation
certificate, not a time-only switch. The observed family is similar to R1,
not fundamentally a different failure: grasp/pull, premature release, insufficient
travel, then retreat and sustained plateau.

Verified R1/4025 geometry-V2 reference succeeded at372 with prefix186. Its
pregrasp error was0.361mm; measured pull progressed0.102852→0.128279m.
This establishes prior physical utility, NOT automatic R3 compatibility.

The untouched V2 collector cannot apply:
1. Its source validator pins R1 and seed4025, rejecting R3/4030.
2. R3 trigger travel differs from calibration by3.366087mm and live handle by
   3.365945mm, exceeding its3mm neighborhood bounds.
Do not bypass either guard or misattribute R3 data to R1 lineage.

## Recommended next physical step
First register and CPU-screen an R3-specific branch at measured state180 using
the known geometry-V2 orientation/offset, actual R3 independent finger joints,
and new live handle position. If that revalidation passes, meter ONE new guarded
partial-pull correction preserving the exact180-action R3 prefix,516 horizon,
official success predicate and new R3 lineage. Target crossing the actual opening
threshold with feedback, then release/retreat. No retreat-only trial and no
unchanged-R1 collector invocation recommended.

This turn made no collector/pipeline edits and no simulator/policy-weight/evaluation
reads. Only TRAIN diagnostic/reference artifacts, robot FK, authored scene and
original predicate code were inspected. JSON preserves source hash, limits,
contact interval, arm poses/orientation differences, trigger and reference facts.
