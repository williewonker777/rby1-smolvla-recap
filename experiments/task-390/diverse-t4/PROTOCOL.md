# Diverse-T4 test: does the advantage text pick the efficient behaviour out of diverse attempts?

TASK-390, Claude, 2026-12-03 11:00 KST.
User request: "이 논문이 효과가 있다는게 궁금한데 하나의 작업에 대해서 다양한 모션 동작으로 데이터를 쌓아서 확인해봐".

This design was fixed before any production diverse rollout and before any test episode. The only earlier simulator run is the 12-rollout pilot in `pilot/`, which is never used for training or testing.

## Why this test
The 12-02/03 twin ablation found that the advantage text does not help with our data.
- On the public seeds, the Round12 RECAP specialists scored 73 against 90 for their no-text twins.
- The likely reason: B0's attempts on a scene are nearly identical. Successful T4 runs vary by only about 3% in length. Where outcomes differ, the label marks a whole run rather than the decisive actions.

The question is whether, once the data contains truly different attempts of the same task, RECAP's conditioning selects the better ones. The twin, trained on the same data without the text, cannot do this.

## Task and diversity
- **Task:** T4 ("Open the top drawer of the cabinet").
  - Short horizon (516 steps).
  - B0 succeeds on about 70% of TRAIN scenes.
  - The Round13b pipeline exists, and the Round13b RECAP specialist gives the monotonous-data arm.
- **Diversity:** the execution speed of B0's own action stream (`collect_diverse.TimeWarp`).
  - Speeds 0.5, 0.63, 0.8, 1.25, 1.6 and 2.0. They are log-symmetric, with geometric mean 1.00.
  - Each TRAIN scene 4000–4039 gets one rollout per speed, as repeats 10–15: 240 rollouts.
  - With the 80 Round13b rollouts at speed 1, each scene has 8 attempts at 7 speeds.
- **Why speed:**
  - It changes efficiency (time to complete) and can change success, while keeping B0's own path.
  - A single observation does not reveal how fast the coming chunk will move. So the text carries action information that the image does not, which is the condition under which conditioning can matter.
  - The speeds are symmetric around 1. Plain fine-tuning on them (the twin) therefore has no net push toward faster or slower execution.

## Labels and training (Round13b rules unchanged)
- **Corpus:** the Round13b-T4 corpus plus the 240 diverse rollouts (`build_corpus.py`; T4 cap 460).
- **Critic:** refit on the new corpus (`value_fit.py`).
- **Advantages:** Monte Carlo, with reward −1 per step and −H on failure, over 2H.
- **Threshold:** the 60th percentile of the Round13b speed-1 B0 rollouts' advantages, with a zero floor. Oracle demonstrations and verified corrections are forced positive.
- **Training recipe for every arm:**
  - 2.12 passes over T4's eligible frames.
  - B0 init, VLM language layers trainable.
  - Batch 16, seed 1000.
  - RECAP arms: 30% text dropout and a "positive" deploy.
  - Twins: DROPOUT 1.0 and an unconditional deploy, on the same frames, sampling order and steps.

## Arms (`arms.py`)
| arm | data | text |
|---|---|---|
| B0 | – | – |
| recap-mono | Round13b-T4: B0 r0/r1 + v2 corrections | yes (the Round13b specialist) |
| twin-mono | same | no |
| recap-div | Round13b-T4 + 240 speed-diverse rollouts | yes |
| twin-div | same | no |

## Test (`eval.bash`, `report.py`)
- **Seeds:** 100 fresh T4 seeds, 9700–9799. They are never evaluated or trained on (scan 10:53).
- **Evaluator:** the stock evaluator, horizon 516, n_action_steps 50.
- **Per seed:** success, and steps. Steps is the step at which success was declared, or 516 for a failure.
- **Bootstrap:** a paired seed bootstrap, 10,000 resamples with `default_rng(1000)`, reporting the 2.5 and 97.5 percentiles.

**Primary comparison:** recap-div minus twin-div in mean steps.
- It passes when the upper 95% bound is below 0, meaning RECAP completes T4 faster than the same training without the text.

**Secondary comparisons:**
- The same pair compared on successes (pp).
- The same pair compared on steps, using only seeds where both succeeded.
- The mono pair.
- The interaction: the div difference minus the mono difference.
- Each arm against B0.
- The diversity effect within RECAP and within the twins.
- Throughput.
- Diagnostic only: the positive-label share by speed (`label_by_speed.py`).

## Interpretation (fixed now)
- **Primary passes and the mono difference includes 0:** the conditioning works once the data has diverse attempts. Our earlier null result came from monotonous data.
- **Primary fails:** even with deliberately diverse attempts on the same scenes, this SmolVLA's text conditioning does not select the efficient behaviour. The limit is then the model or critic, not the data.
- **Successes are secondary:** the T4 specialists are near the ceiling (39/40 on fresh seeds).
- **No arm here enters a public candidate.**

## Pilot rule
- The pilot is 12 rollouts: scenes 4000–4001, all six speeds, in `pilot/`.
- It only checks that every speed runs in the simulator.
- If a speed's pilot rollouts crash the simulator, that speed is dropped together with its mirror speed.
- A task failure at some speed is data, not a reason to drop it.
