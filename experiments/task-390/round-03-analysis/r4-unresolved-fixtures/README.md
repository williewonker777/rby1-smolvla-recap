# R4 unresolved fixture-clock diagnosis (CPU/read-only)

Scope: the exact latest R4 TRAIN repairs `T4/4037`, `T4/4038`, and `T6/4038` only. This analysis reread their saved physical arrays; it did not start Isaac, use GPU, read R5 evaluation outcomes, modify a collector, or register a trial.

## Reproduction / integrity

`verification.txt` independently imported the frozen dispatch and called it on every recorded diagnostic prefix. It proves each case has no active guard hit, its child prefix (`states`, `actions`, `simulator_targets`, `camera_times`) is bit-identical to the autonomous parent, and its controller is all zero / stage is `parent_policy`. The child SHA256 values match their existing R4 audit records.

`physical-clock.json` additionally records pre-action indices `0, 50, ...` (genuine 50-action replanning pre-states), all predicate components, source hashes, and nearest physical condition.

## Findings

* **T4/4037 and T4/4038:** The active `drawer_partial_released_stall_v1` proof fails solely on its strict `progress < .11` condition once every other condition is true. At the physical 200-action pre-state, drawer travel is respectively `0.111206368m` and `0.114286818m`, official-open is still false, and there are 316 actions left. These exceed the limit by `1.206mm` / `4.287mm`; therefore this was an over-narrow progress band, not missing trace data or a replay mismatch.
* **T6/4038:** The active release-slip proof saw a real closed near-contact knob progress of `0.421312094`, then a 12-action open-hand retreat with knob progress effectively zero. At action 139 every condition except the mandated residual band `(.10, .33)` is true. The 150-action pre-state has the same zero progress and additionally misses the short retreat delta. This is a full-release event, not the existing **partial** release-slip type.

## Decision boundary

These are **not success demonstrations**. If and only if the independently running R5 science gate rejects promotion and a next TRAIN-only experiment is registered, two narrow candidates are evidence-backed:

1. T4: re-evaluate the partial-drawer upper progress cap to cover the two measured non-open plateaus (with an explicit safety bound and a new one-shot physical registration).
2. T6: define a separate full-release—not partial-release—guard; do not weaken the present partial-band predicate.

Neither candidate has a physical recovery result for these exact families, so neither may enter training or be called successful without that registered replay.

## Code references

* `round-03-repairs/repair.py:272-281` calls frozen dispatch over every saved diagnostic prefix; `:297-314` binds the physical child to its parent and outcome.
* `next-round/code/round2_repair.py:39-42,159-170` selects T4 drawer-only and T6 fixture+knob recipes, with knob priority on an exact tie.
* `followup/code/iter_recap_drawer_followup.py:32-55` contains T4's `< .11` active predicate.
* `followup/code/iter_recap_appliance_followup.py:67-88` contains T6's residual partial-release predicate.
