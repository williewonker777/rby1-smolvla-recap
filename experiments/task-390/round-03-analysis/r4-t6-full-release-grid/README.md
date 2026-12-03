# T6/4038 full-release candidate clock (CPU/read-only)

This analysis uses only pre-existing physical arrays. It did **not** start Isaac, use GPU, inspect R5 evaluation outputs, register a replay, or change any sealed source or data. `evidence.json` preserves the exact 14-arm state/action/target vectors and 12-/50-action signed windows at native pre-action indices 100, 150, and 200.

## Result

A **future-only candidate** exists at native 50-action pre-state **T6/4038 action 150**—but it is a measured *failure-state attestation*, **not a verified successful recovery**.

* Integrity: the scripted no-takeover child has the same `states`, `actions`, `simulator_targets`, and `camera_times` as its parent; controller is zero throughout. Parent SHA256 is `8acbb2…a4ea`; child SHA256 is `402593…a4ea`.
* The actual knob reached `0.421312094` at action 78, remained at least `.35` through action 90, fell to `<=.01` at action 95, and is a 13-frame open-hand / zero-progress state by action 150. This is directly stored history, so the release remains attestable after its immediate retreat has settled.
* At action 150 (10.000000382s): progress is effectively zero, hand is open, distance is `0.131613649m`, and the last 12 actions have zero signed progress and only `+0.012588693m` distance change. The preceding 50 actions record `−0.009387380` progress and `+0.074166318m` distance; the stronger release occurs at action 100's trailing-12 window (`−0.298716301` progress).
* The 150 state retains 278 original action slots. Two independently audited, successful T6 partial-release corrections used exactly **199** teacher actions at cuts 135 and 157, leaving 79 slots here. Its distance lies within their measured trigger-distance range `0.123873454–0.145347788m`.

## Why 150, not 100 or 200

* **100** records the large signed release but the hand is still closed and distance is only `0.057447330m`; it is not the settled open-hand state.
* **150** is an actual 50-action replanning pre-state and satisfies the measured history/open/stability/budget facts above.
* **200** still has enough nominal time (29 slots after the 199-action precedent), but its distance is `0.349909650m`, outside both previous trigger distances and after a further `+0.218296002m` retreat. No predecessor evidence attests it as a comparable takeover state.

## Strict boundary

The existing guard deliberately accepts only a residual partial slip `(.10, .33)` (`followup/code/iter_recap_appliance_followup.py:67-88`). T6/4038 is zero-progress full release, so it must **not** loosen that rule or reclassify this no-takeover. Only after the separate science decision rejects promotion could a newly registered TRAIN-only test add a **separate full-release predicate** using the stored peak-to-zero history at action 150. The two physical success precedents had residual progress `.294449210` and `.307884634`, so they support the action budget and proximity comparison—not success from zero progress.

## References

* `round-03-repairs/repair.py:272-314` — per-prefix frozen dispatch and bound child/parent audit.
* `followup/code/iter_recap_appliance_followup.py:67-97` — old partial-slip requirements and no-reset retry plan.
* `followup/RESULTS.md:5` — audited T6/4025 physical correction: cut 135 + 199 teacher actions.
* `followup/audited/t6-release-slip-4025.json` and `next-round/replay-audits/T6-4032.json` — cuts 135/157 and 199-action audited success evidence.
