# Train-only value/conditioning audit

Scope: finalized round-01 R3 training corpus only; original R1 comparison uses the identical first 700 trajectories. No screen, confirm, public, or development outcomes were read. This is descriptive evidence, not a policy-effect experiment.

Validation: exact regeneration of all 795 R3 and 700 R1 episode label arrays; manifest/label/prediction hashes checked; terminal math tests passed.

## Certified failed approaches
Across 12 certified failed-grasp windows, failed-parent labels are positive on 72/187 frames. These windows have closed-gripper empty retreats and little object lift, not a guessed time-only stage.
The evidence is measured on replayed prefixes: parent action arrays match exactly, maximum observed proprioceptive replay error is 0. This does not independently compare every hidden simulator state. Successful-child prefixes can legitimately have different hindsight values; they are excluded from actor sampling.

## Shared-700 failed terminal tails

| Task | Horizon | 50-step normalized cost | R1 positive / frames | R3 positive / frames |
|---|---:|---:|---:|---:|
| T1 | 542 | 0.04613 | 0/50 | 50/50 |
| T2 | 528 | 0.04735 | 0/550 | 359/550 |
| T3 | 760 | 0.03289 | 730/850 | 799/850 |
| T4 | 516 | 0.04845 | 0/350 | 92/350 |
| T5 | 812 | 0.03079 | 0/50 | 0/50 |
| T7 | 1254 | 0.01994 | 238/700 | 671/700 |
| T8 | 594 | 0.04209 | 0/150 | 39/150 |
| T9 | 1044 | 0.02395 | 0/650 | 600/650 |
| T10 | 1296 | 0.01929 | 178/800 | 639/800 |

Across all finalized autonomous failures (including newly collected parents), the terminal-50 region is positive on 4682/6150 frames. Only 12 of these positive frames have nonpositive estimated advantage: negative thresholds alone do not explain the effect.

The fixed T1 oracle t47..58 audit window changed from 0/600 to 495/600 positive. This shows restored support, not semantic grasp recognition across all tasks.

## Mechanism: evidence versus inference
- Evidence: for the final 50 actions there is no bootstrap. Advantage equals the true task-scaled remaining return minus the current OOF value. A failing horizon has return near -0.5, but many predicted values are more negative; their residual is positive. Individual values/returns and counts are in terminal_episode_effects. The failure penalty is applied once; no unfilled arrays or off-by-one terminal error was found.
- Evidence: 50-step time cost shrinks with task horizon, while failure carries a fixed normalized -0.5 terminal penalty. Per-task thresholds can also be negative. Thus positive conditioning is a relative-advantage class, not a success or valid-grasp class. Most positive failure tails here have truly positive estimated advantages, not merely negative-threshold inclusion.
- Evidence: R1-to-R3 changes combine different critic representations/training populations and different calibration populations (R1 original autonomous vs R3 latest autonomous). Shared-frame comparisons control observations, not these causes. They do not isolate which change caused the flips.
- Inference: snapshot-only value features can alias successful progress, empty retreats, and stalled states; compressed RGB grids can further lose grasp detail. Cache motion diagnostics are provided but do not establish perceptual aliasing causally. No policy regression or evaluation success claim follows from this audit.

## Single next critic improvement
Most defensible next experiment: replace the snapshot MLP with a temporally conditioned critic over causal RGB-grid/proprioceptive history (no privileged state, outcomes, or elapsed-step input). Preserve true outcomes, task scaling, OOF family isolation and the registered advantage rule. The evidence motivating temporal context is positive conditioning during measured empty retreats plus large failure-tail value bias. Pre-register phase-stratified OOF calibration checks alongside global MAE before fitting; do not tune from evaluation results. This is a hypothesis, not a guaranteed fix: an unobserved finite-horizon clock can remain aliased even with temporal context. Do not blanket-relabel failed episodes negative or mask errors using newly selected thresholds.

All detailed counts, frame flips, source/outcome strata, physical proof joins, tail feature-motion summaries, and source hashes are in value_policy_label_audit.json.
