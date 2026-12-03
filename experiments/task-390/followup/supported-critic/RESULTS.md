# Support-aware finite-horizon critic — FAILED joint acceptance

One preregistered full795-episode train-only fit, two family-disjoint folds,seed1000,1,600updates/fold, CPU/two Torch threads. No hyperparameter retry, actor change, held-out policy evaluation, or edits to frozen R3/temporal/horizon artifacts.

Preregistration SHA256 `d46221e9ed865fcf9d79725be4576b393f7f4b5b10e1b2310c6a9ac88bed5f46` sealed before fitting.

## Independently quantified original violations
Of359,637 observations, frozen snapshot values violated the legal lower bound on30,118 (max violation0.43749); horizon-only on34,768 (max0.25729). Among6,150 failed-autonomous terminal50 frames,4,700 snapshot and5,761 horizon values were below support. Raw counts are in prior-support-violations.json.

## Exact support argument
For a trajectory stopping at T<=H, normalized return is G_t=(-(T-t)-H*failure)/(2H). Thus L(t)=-1+t/(2H)<=G_t<=0. A full-H failure has G_t=L(t). The critic predicts L+(-L)*E[u], where201 categorical bins represent u in[0,1]. Inputs are only snapshot RGB/state, task ID, and t/fixed official H. True observed T and outcome are used only to construct supervised targets, never features.

For the final50 actions of a full-H failure, terminal-aware advantage has no bootstrap: A_t=L(t)-V_t<=0. Epsilon=max(1e-7,latest-autonomous task60th-percentile) therefore yields no positive labels there, without an outcome-based label override. The floor covers floating-point roundoff. Approximate40% positive support is only a target/upper bound (up to discrete-frame rounding), not a forced class count.

## Results

| Metric | Frozen snapshot | Supported critic |
|---|---:|---:|
| Global macro MAE | 0.07740851 | 0.05959071 |
| Failed-autonomous terminal50 macro MAE | 0.23397785 | 0.16013502 |
| Failed-autonomous terminal50 macro absolute episode bias | 0.22771627 | 0.16013502 |
| Support violations | 30,118/359,637 | 0/359,637 |
| Failed-autonomous terminal50 positives | 4,682/6,150 | 0/6,150 |
| Certified empty-retreat positives | 72/187 | 32/187 |
| T1 normal oracle t47..58 positives | 495/600 (82.50%) | 311/600 (51.83%) |

**Joint acceptance is false**: six of seven gates pass, but T1 support fails both >=60% and baseline-minus10pp floors. Global MAE alone passes; the fit report viable=true is not experiment acceptance. Calibration per task retains both classes with >=10% actual positive samples.

| Calibration task | Positive | Total | Positive share |
|---|---:|---:|---:|
| T1 | 641 | 1890 | 33.92% |
| T2 | 749 | 2374 | 31.55% |
| T3 | 938 | 3800 | 24.68% |
| T4 | 605 | 2059 | 29.38% |
| T5 | 983 | 2458 | 39.99% |
| T6 | 491 | 1281 | 38.33% |
| T7 | 2114 | 5657 | 37.37% |
| T8 | 678 | 1696 | 39.98% |
| T9 | 1859 | 4691 | 39.63% |
| T10 | 2330 | 5824 | 40.01% |

## Verification and limits
Five legal-transform/support/threshold/causality tests passed. Independent NumPy clock/support reconstruction and saved-checkpoint inference reproduce all795 prediction arrays exactly (max error0). All795 labels and floor-adjusted per-task thresholds reconstructed; all359,637 predictions within legal support; all failed autonomous trajectories verified full-H. Full source/outcome/all-frame/terminal/suffix counts and all12 proof-window counts are included in comparison.json. Compile/F,E9 checks pass.
This adaptation removes the identified impossible-support failure mechanism, not every conditioning error. It combines legal-support parameterization with the preregistered nonnegative-advantage threshold floor, so their separate contributions are not identified here. Improved global value error and zero terminal positives do not justify ignoring the T1 support loss. No acceptance override, threshold tuning, or further fit was performed.

Artifacts: preregistration.json/.sha256, prior-support-violations.json, fit.log, comparison.json/.log, value/.
