# New calibrated envelope screen: approach-only corridor rejected

## New method and calibration
Read authored left finger l2 mesh (226 vertices), transform mesh points into its
rigid-link frame, then apply actual calibrated robot FK with independently
measured finger joints from the exact diagnostic. Build a conservative convex
envelope. Compare against each of9 authored Drawer001 collision pieces moved
by measured drawer travel, in robot coordinates. Intersection is a3-variable
linear feasibility problem over both convex-hull halfspace sets; inflate each
shape by1mm. This is not a reproduction of PhysX cooked convex decomposition.

On all60 actual states186..245, envelope intersection/no-intersection matches
whether the following action reports l2 contact:60/60. First overlap is state221,
the first contact/drift interval. All subsequent contacts identify envelope
overlap with Drawer001_Collider4_m.

Collider4 bounds at takeover: x[.681815,.689832], y[-.158670,.159327],
z[.945989,1.035063]m. Its broad y/z and8mm thickness identify a panel-like slab,
rather than a small handle bar. This narrows the earlier actor-only ambiguity.
Collider6 is another nearby broad slab at x[.690690,.701230].
These are geometric interpretations, not recorded PhysX collider IDs.

## One explicit candidate screened
Keep x10mm behind the observed contact-onset region while aligning y/z to
nominal grasp; then advance only x into the nominal grasp. Preserve current
open fingers and nominal original grasp orientation. Sample10 waypoints per
segment using the calibrated USD IK and the same starting measured state186.

All20 samples are kinematically feasible (maximum position error0.337mm).
However12/20 have conservative envelope intersection. The fixed nominal endpoint
[.633426,-.009994,.987366] intersects Collider4 and Collider6 despite only
0.0135mm IK error. Thus changing path order alone does not resolve the endpoint
configuration problem. It would still drive the open l2 finger into the panel
envelope before closing.

## Decision
Reject this corridor before simulator use. No new diagnostic GPU trial or
recovery collector proposed. A mathematically different *terminal configuration*
(e.g. a validated closing-axis tilt/opening schedule) is needed; the current
request does not justify choosing one without separate full-hand geometry and
contact/grasp validation. Merely withdrawing10mm or delaying insertion cannot
solve a fixed endpoint intersection.

## Limits
The full finger convex envelope fills concavities.60/60 agreement calibrates
this observed window only, not every alternative orientation. Other arm/hand/
camera collision volumes were not screened, and sampled configurations do not
prove continuous-path clearance. No success or failure label fabricated.
Original/frozen scripts and data remain unchanged; CPU-only TRAIN artifacts.

## Reproduction and verification
drawer-corridor-screen.py writes drawer-corridor-screen.json with all60 measured
classifications,20 candidate waypoints,9 transformed piece bounds and limits.
Checked60/60 classification agreement, first overlap221,12 candidate overlaps,
and endpoint intersection. Compilation passes.
