# Exact diagnostic contact result — TRAIN T4/4025

**Result:** the new pregrasp drift coincides specifically with open **left finger l2**
contact against the **StorageFurniture136_Drawer001 rigid actor**. No new
grasp/pull happened. This is contact correlation, not signed-force attribution.

- Replay246 action intervals; all pre/post state, drawer and TCP alignment errors
  are exactly0.0.1065 raw drawer header records,939 involving fingers.
- Original policy prefix: l2↔Drawer001764 records over actions77..151
  (peak contact impulse norm4.1668); ee_left↔Drawer001126 records over84..110
  (peak7.8183). These are separate original-policy contacts, not recovery impacts.
- Recovery actions186..220: no reported robot-scene contacts and zero drawer loss.
- Action221→observation222: first l2 event and first drawer loss0.8223mm.
  Next action222 loses1.2948mm, with peak norm0.061216.
- Actions221..233:91 l2 header records over13 control intervals;
  travel falls11.3691mm. No l1, ee_left, other arm or other cabinet actor
  reports appear in this interval.
- Guard/hold234..245:84 l2 records; peak0.019333. Residual loss0.1010mm.

Independent measured finger positions:
before contact l1=-45.0735mm,l2=44.9213mm;
first drift l1=-45.0287mm,l2=44.2591mm;
at guard l1=-45.0051mm,l2=43.9069mm.
Thus l2 retracts1.0145mm despite an open command, while l1 stays near nominal.
The previous symmetric-finger reconstruction uncertainty is now resolved for
these recorded frames.

**Limits:** full actor paths identify the finger and drawer body, not which
drawer collider (handle versus front rail). Hand and camera shapes share the
ee_left actor; no recovery ee_left event was reported, but that does not certify
all mount geometry clear. Stored impulses are unsigned maxima per contact-report
header, not net forces; record counts are not distinct physical impacts.

**Readiness:** enough evidence to focus a later calibrated trajectory screen on
l2 clearance in the final pregrasp segment, using measured independent finger
positions. Not enough to certify an above/side approach or its force direction.
Contact normals/points or validated cooked-shape clearance remain needed.
No new simulator run, patch, teaching data or success claim this turn.

Companion drawer-contact-result.json preserves source hash, full normalized actor
pairs, per-window counts, alignment maxima, and independent finger measurements.
