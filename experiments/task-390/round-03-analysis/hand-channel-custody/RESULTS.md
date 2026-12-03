# Per-hand RECAP correction coverage (TRAIN only)

Independently joined all 184 saved, actual positive CPU predictions (R4 and R5,
two matched noise seeds) to 23 physical successful TRAIN repairs. Every child
preserves the true prefix. The gripper gate is the unchanged simulator >0.5.
Counts are measured command steps in the selected windows, not independent
observations or episode success rates.

- 20 families have changed gripper commands in the examined windows, all left
  closed-to-open. Right has no changed command in these windows only.
- At the actual off-clock takeover state (a hypothetical immediate policy
  query), 994 unique changed physical steps; across the two noise draws R4
  missed 1,888/1,988, R5 missed 1,893/1,988. One family's misses went down,
  five went up, 14 tied. R4 and R5 each missed 12/312 unchanged left targets.
- From the real *preceding* native query, after the actual takeover boundary
  but before that predicted 50-action chunk ends, 401 unique changed steps;
  both models missed all 802 predictions. We never count a prefix step as a
  teacher action. A query before takeover could not see later symptoms, so
  this is evidence of wrong timing for supervision, **not** proof the model
  should have already switched then. Prior independently confirmed old
  on-clock T3/4027 remains the separate causal entry example.
- Do not replace or relabel any original, smear teacher targets backward to
  earlier inputs, use evaluation rows, or claim a model metric/rollout gain.
  Aim for actual guarded successful new native entries, then verify that
  a later optimizer sampled those exact rows, before reevaluating unchanged.

Proof SHA-256 `72238c7cfb29ec378e2e24df992fe2abecc489213d50695771b71e4c3e3ee34c`.
Three CPU checks pass. No model updates, GPU, or evaluator outcomes.
