# T4/4025 physical failure: pre-contact approach pushes drawer closed

## Ranked finding
1. **High-confidence evidence:** open-finger pregrasp causes drawer regression, before
any close or pull command. Not post-grasp slip.
2. **High-confidence evidence:** the target was stale after the handle moved;
excellent endpoint tracking is not excellent live-handle grasp alignment.
3. **Unknown:** which finger/palm/mount surface contacted the handle or drawer,
and whether orientation branch or approach clearance is causal. No contact/link
trace exists in the saved execution.

## Numerical phase timeline (15Hz)
- Prefix0..185: exact original target replay; drawer reaches0.100971m.
- Open186..189: progress unchanged; TCP near[.5423,.0578,1.0317].
- Approach190..198: progress unchanged; ends TCP[.5918,.0543,1.0711].
- Pregrasp199..233: progress falls to0.089755m. First loss>1mm at223,
  2.467s after takeover. Fingers remain open.
- Guard234: progress0.089601m, loss11.369mm; handle moves+x11.369mm.
  TCP-live-handle distance22.17mm despite0.540mm stale-target position error
  and0.001176rad orientation error.
- Rejected hold234..515: no close, pull, release or withdrawal executed.
  Final loss11.514mm; fingers remain open throughout the suffix.

Original TRAIN4025,4026 and4027 replay witnesses each show exactly0.0m change
in drawer travel between186 and234. The new pregrasp, not autonomous drift,
caused the observed regression. Their original first-attempt partial plateaus
are0.100971m,0.106507m and0.052746m respectively.

## Geometry/code comparison
oracle.py pull_drawer uses live handle+[-.008,-.01,0] and an approach offset
-.10*approach+.02*UP with beta60/gamma40. The followup uses those same contact
semantics. Drawer travel increases toward-x; observed closing moves handle+x.
There is no evidence of an offset/sign implementation error.
The initial handle was[.6414,0,.9874]; stale grasp target[.6334,-.01,.9874].
By guard234 the handle is approximately[.6528,0,.9874].

## Bounded decision
Do not relax the regression guard or chase the moved handle: either could push
the drawer further closed. No validated collision-free alternative follows from
these measurements alone. No new revision or4026/4025 physical retry proposed.
A contact-resolved TRAIN trace or collision-checked alternate insertion path is
needed to distinguish finger, palm and mount interference. This is an unresolved
physical approach limitation, not evidence against the partial-progress detector.

## Artifacts and checks
drawer-physical.py reads only TRAIN files and reproduces drawer-physical.json,
including execution hash, numeric stages, all three replay comparison samples,
true failed outcome, and exact186-action prefix check.
No evaluation data, GPU, remote, frozen-code edits or new rollout performed.
