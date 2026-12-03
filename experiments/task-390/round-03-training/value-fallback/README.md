# Separately authorized fixed equal value fallback

The actual Round03 primary fit is scientifically rejected: common874 macro MAE
0.07766696706336737 exceeds 1.02 × 0.07517114784218011; the other eight fixed
gates pass. Its files and original no-automatic-fallback contract remain unchanged.
This directory defines one **new, separately reviewed** downstream method.

## Immutable method

```
R4_prior = 0.5 * project(old_snapshot) + 0.5 * project(R4_primary)
candidate = 0.5 * R4_prior + 0.5 * project(Round03_primary)
```

Expanded coefficients are exactly 0.25 / 0.25 / 0.5; no fitting, sweep, or adaptive
coefficient. Every constituent is projected before mixing. Calibration uses
only the same full 50 current R4 TRAIN parents. The prior mixture is the actual
selected R4 ensemble, not its rejected primary.

- Reuse exact selected R4 values for shared874, rechecking unchanged physical
  episode contents and byte-identical feature arrays against the original cache
  and the independently sealed primary baseline-reconstruction receipt.
- Only the 73 new physical TRAIN rows run inference through the two older
  constituents. Their task/seed families must have never appeared in either
  older constituent's training or held-out population; routing is still the
  original deterministic family fold.
- Reproduce the full actual primary rejection from its raw predictions before
  attempting the blend. Its code, reports, snapshots and outcome remain sealed.
- Apply the identical nine primary gates, including the common874 +2% limit,
  unchanged failed-tail limits, T1 support, latest task-class support, legal
  range, zero failed terminal positives, and training-fold constant comparison.
- Reload all three sets of checkpoints in a second inference pass (shared874
  prior stays byte-exact reused), reproduce arrays and every gate, and separately
  reconstruct scalar terminal-aware advantages and flags before publication.
- Original unsuccessful teacher suffixes are not forced positive. No official
  policy-evaluation outcomes are read or used for thresholds.

## Commands — leader executes only after review

```bash
F=agent-workflow/local/evidence/task-390-recap-iterations/round-03-training/value-fallback
bash "$F/run.bash" check
bash "$F/run.bash" run --execute
bash "$F/run.bash" select --execute
```

Default output is sibling `fixed-equal-value/`, with `value-contract.json`
sealed before blend inference. Any previous/partial directory stops a new run;
any scientific gate failure returns exit 10 without actor labels/report.

Passing artifacts match the primary interface:
`fit-receipt.json`, `value-report.json`, `value-labels.npz`,
`verification.json`, then `selection.json`.

Selection kind is `round03-verified-train-value-choice-v1`, method is
`fixed_equal_prior_ensemble_and_fresh`, and it carries the same four
`selected_files` paths/hashes plus `primary_rejection_fit_receipt_sha256`,
`no_policy_screen_used=true`, `no_adaptive_weight=true`,
`value_contract_sha256` and `weights=[0.25,0.25,0.5]`.
Fit retains exactly the nine existing Boolean checks. Proof has
`eligible_for_round3_training`, all three exact-reconstruction flags, and
`verified_episodes=947` for the current corpus. No score improvement or model
promotion follows from value-fit success alone.

## Test scope

Tests inspect actual primary rejection metadata, the sealed corpus, bound
feature-cache rows, and one new TRAIN sequence inferred through the old
constituents. Artificial arrays test the order of projection and averaging.
They do **not** evaluate a whole-population blend, write a production method
contract, run an optimizer, start policy training, or use GPU/simulation.
