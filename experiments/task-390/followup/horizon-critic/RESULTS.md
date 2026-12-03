# Finite-horizon clock-only critic — FAILED joint acceptance

One preregistered full795-trajectory train-only OOF fit, seed1000, two unchanged family folds,1,600 updates each, CPU/two Torch threads. Only feature change: snapshot592 + causal elapsed frame index divided by fixed official task horizon. No true episode length, final outcome, future, controller/provenance, or padding flags are inputs. Actor remains untouched and clock-free. Temporal ablation artifacts and all original sealed artifacts are unchanged.

Preregistration SHA256 `ce261a9876e2db42869cccac6acbed0500643d7a41f04281a1bdfd84940cd8a2` was sealed before fitting. No retries or tuning.

| Metric | Frozen snapshot | Official horizon clock |
|---|---:|---:|
| Global task-macro MAE | 0.07740851 | 0.06319990 |
| Failed-autonomous terminal50 macro MAE | 0.23397785 | 0.06082026 |
| Failed-autonomous terminal50 macro absolute episode bias | 0.22771627 | 0.06002419 |
| T1 normal oracle positives | 495/600 (82.50%) | 436/600 (72.67%) |
| Failed-autonomous terminal50 positives | 4682/6150 (76.13%) | 5661/6150 (92.05%) |
| Twelve certified empty-retreat-window positives | 72/187 (38.50%) | 15/187 (8.02%) |

Global MAE improved18.36%; failed-tail MAE improved74.01%; absolute episode bias improved73.64%. T1 support meets its preregistered retained-support floor narrowly, and certified empty-retreat positives decrease markedly. However failed-terminal positive share **increases15.92percentage points**, rather than decreasing by the required5points. Thus joint experiment acceptance remains **false**, despite five of six gates passing. Frozen globalMAE gate `viable=true` is not experiment acceptance.

This is evidence that explicit finite-horizon state helps task-scaled value calibration on this training set; it does NOT establish a fix for failed-terminal positive conditioning. The sign/quantile classification can remain problematic even when error magnitude shrinks. No policy-performance claim, new candidate selection, or promotion is authorized by these results.

Independent validation: four tests of causality/official-H normalization/episode-length invariance passed; NumPy-built clock inputs and saved-checkpoint inference exactly reproduce all795 prediction arrays (max absolute error0). All795 label arrays and per-task60th-percentile thresholds independently reconstructed. Family isolation checked; compile/F/E9 lint passed. Capacity differs by256parameters (213,193→213,449), and seed-identical initialization is not strictly capacity matched.

Artifacts: `preregistration.json`, `comparison.json`, `comparison.log`, `fit.log`, `value/`. No screen, confirm, public, or development evaluation results were read. One experiment complete; no further fitting or threshold changes performed.
