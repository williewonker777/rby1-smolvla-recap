# T4 calculated terminal-pose alternatives:36 candidates,2 screened survivors

## Geometry and bounded design
Same calibrated FK/authored geometry as the60/60 measured l2 contact-onset
screen. Extracted collider extents identify Collider1 as the transverse bar,
2/3 as supports,4..9 as drawer panels. Both independently measured open fingers,
hand-body hull and camera-mount hull are tested against all9 pieces, with1mm
inflation per convex envelope. Candidate grid:
beta={40,50,60}deg,gamma={40,60}deg,xshift={-20,-8,0}mm,zshift={0,+10}mm;
yshift=-10mm. This is36 predetermined alternatives, not simulator trials.

34 candidates fail open endpoint clearance. Two survive:
beta40/gamma40,xshift-20mm,zshift0 or+10mm.
Both also clear40 approach samples (interpolated orientation) and have IK
position errors below0.34mm. Endpoint clears2mm inflation per shape, but not3mm.
During the sampled ordinary binary-close sweep (35,25,15,5,0mm half opening),
only handle Collider1 intersects finger envelopes; no panel/palm/camera hit.
The+10mm candidate reaches both finger envelope contacts at5mm, versus0mm for
zero shift, and has the larger joint margin0.48235rad vs0.48079rad.
Therefore select+10mm, not arbitrary trial-and-error.

## Selected executable
NEW P/vla_lab/scripts/iter_recap_drawer_geometry_v2.py
--parent E/autonomous/train/T4/seed-4025 --output <NEW registered root>
collector_kind=iter_recap_drawer_geometry_v2.
Strict failed R1 TRAIN T4/4025 only. Same measured release/stall detector and
original action replay; expected prefix186. Live pose/travel neighborhood guard
rejects deviations>3mm. No new reset after takeover, original516-action horizon
and official success unchanged; failures retained. Existing collectors frozen.

The selected pregrasp offset is[-.020,-.010,+.010]m relative to live handle,
beta40/gamma40. Before binary closing require measured5mm/.05rad pose tolerance
and no>2mm drawer regression. A read-only raw PhysX subscriber vetoes any
Drawer001 contact during approach (including fingers previously omitted by
scene_contact). On veto/regression it opens and commands the prior measured safe
pose, then holds; it never continues insertion. During binary close/pull,
finger contacts are intentional but hand/camera actor contact and progress
regression still veto. Small feedback pulls stop on exact original-open component,
then release/retreat. No continuous-aperture action encoding.

## Time and claims
Approach estimate5.70s includes nominal move/settle allowance;22s (330 actions)
remain at original trigger. Closing, incremental pull and retreat have remaining
budget but actual dynamics may consume the horizon. Original horizon is never
extended.

This is a geometry-supported *experimental* collector, not certified recovery.
Convex-envelope nonintersection is conservative for those sampled shapes;
intersection with the handle does not prove stable force closure. Sampling does
not prove continuous swept clearance. Other arm-link collisions were not screened.
Abort reverse is a bounded return to a previously measured configuration, not a
guarantee against dynamic contact. Raw actor paths cannot disambiguate panel
vs handle during closing; progress guard and official success remain decisive.
No GPU/physics attempt or new data-success claim made.

## Validation
drawer-grasp-ranking.py/json records all36 variants, rejection reasons, closing
sweeps,40 samples for each survivor and margins.3 focused CPU tests pass (raw
contact rules, measured pose/regression gate, unchanged detector certificate);
lint E9/F, compile and --help pass.
