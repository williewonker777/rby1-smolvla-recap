# Bounded authored-contact feasibility audit: unresolved

## Retrieved geometry (CPU, no simulator)
The authored USD assets are available, not missing:
-12 relevant robot colliders inventoried (left arm/gripper and camera mounts).
-Each left finger mesh has226 authored vertices and uses PhysX convexDecomposition,
 max256 convex hulls,64 vertices per hull,8,000,000 voxel resolution, shrinkWrap=true.
 Explicit finger contactOffset=0.001m and restOffset=0.
-Hand body and camera mount each use64-vertex convexHull.
-135 scene cabinet/drawer colliders inventoried; target StorageFurniture136_Drawer001
 contains9 individual collision meshes (including8-vertex pieces).

## Calibration and measured gap
Frames222..234 measured arm FK exactly reproduces recorded TCP (max error0.0m).
Measured normalized left opening ranges0.9879105..0.9920862, implying mean
per-finger extension44.456..44.644mm, not simply the nominal45mm command.
The16D state representation preserves average finger spread, not individual
actual finger joints; symmetric reconstruction is explicitly an assumption.

## Why no candidate is certified
Authored finger triangles are NOT the simulation's cooked convex-decomposition
shape set. The saved trace supplies neither those cooked hulls nor per-link
contacts/impulses and independent measured finger positions. A raw-triangle or
TCP collision test cannot certify actual open-finger clearance at the1mm contact
scale. The11.369mm observed drawer closure does not identify the contacting
surface or validate a predicted penetration model.

This audit therefore does not assert that meshes are unavailable; it identifies
the missing calibration between available authored geometry and actual contact.
No collision-volume prediction has been validated against the drift onset, and
no tangential candidate can honestly be labeled feasible. Changing approach
without that calibration would be the speculative retry prohibited by scope.

## Stop condition
No new collector, altered approach, or GPU trial proposed. Existing frozen files
unchanged. New drawer-contact.py reproduces drawer-contact.json inventory and FK
checks. Training-only inputs; no evaluation/remote/physics access.
