# Exact legal-support projection — ALL preregistered gates PASS

**Diagnostic only; INELIGIBLE for the running candidate or lineage activation.** No fitting, optimizer, weights changes, actor change, GPU, or held-out policy evaluation. One declared analysis of the original frozen snapshot predictions, not of the rejected refits.

Preregistration SHA256 `8bf1c62fa0b968b352d5236572f8ee2fdb15fb851e0c8cbe609650e7d3f72450`. All seven gates were inherited unchanged from the support-aware experiment and declared before this analysis.

## Fixed nonparametric transform and proof
V*=max(L(t),min(0,V)), with L(t)=-1+t/(2H), uses only causal frame index and fixed official task horizon. It does not use actual episode length, final outcome, or action provenance. Every true normalized MC target lies in[L,0]. Projection onto that interval cannot increase pointwise absolute error; already valid predictions remain exactly unchanged. Both claims were checked on every observed training target.
Advantages are recomputed using the actual terminal-aware50-step rule. Calibration epsilon=max(1e-7,latest-autonomous task60th-percentile); successful corrective suffix forcing remains unchanged. Full-H failure tail targets equal L, so their nonbootstrapped advantage L-V* cannot exceed zero. No outcome-specific negative relabel is used.

## Actual results

| Metric | Original frozen snapshot | Projected snapshot |
|---|---:|---:|
| Global task-macro MAE | 0.07740851 | 0.07432632 |
| Failed-autonomous terminal50 macro MAE | 0.23397785 | 0.16138614 |
| Failed-autonomous terminal50 macro absolute episode bias | 0.22771627 | 0.16138614 |
| Failed-autonomous terminal50 positives | 4,682/6,150 | 0/6,150 |
| T1 normal oracle t47..58 positives | 495/600 | 495/600 |
| Twelve certified empty-retreat positives | 72/187 | 28/187 |

30,118/359,637 predictions clipped; zero of600 T1 normal-window predictions clipped. All10 current tasks retain both classes and >=10% actual positive calibration. Approximate40% is an upper target, not forced positivity. Full per-task, source, and outcome counts are in comparison.json.

| Calibration task | Positive / frames | Share |
|---|---:|---:|
| T1 | 648/1890 | 34.29% |
| T2 | 682/2374 | 28.73% |
| T3 | 683/3800 | 17.97% |
| T4 | 705/2059 | 34.24% |
| T5 | 983/2458 | 39.99% |
| T6 | 512/1281 | 39.97% |
| T7 | 2001/5657 | 35.37% |
| T8 | 678/1696 | 39.98% |
| T9 | 1395/4691 | 29.74% |
| T10 | 2121/5824 | 36.42% |

## Verification
Independent persisted-output verification exactly reconstructs all795 prediction and label arrays using NumPy clipping and a separate vectorized terminal-advantage implementation. Output hashes, legal support, thresholds, family-preserving original corpus, pointwise error nonincrease, and unchanged valid predictions checked. Synthetic projection, prefix-causality and full-H-failure-tail tests passed. Compile and F/E9 lint passed.
## Recommendation and limits
For the NEXT full cohort only, preregister this fixed nonparametric projection after a fresh critic refit, with the same nonnegative threshold floor and source/phase diagnostics. Do not activate these diagnostic labels or replace the running candidate. Success here establishes a valid finite-horizon value correction and retained training support, not improved policy performance. Certified failed-retreat positives remain28/187; the projection is not a universal semantic action-quality classifier. The simultaneous threshold-floor adaptation is declared, and its separate contribution is not isolated.
Artifacts: diagnostic-labels.npz, diagnostic-label-receipt.json (explicitly INELIGIBLE), comparison.json, verification.json, analysis.log, verification.log. No further model-method iterations were performed.
