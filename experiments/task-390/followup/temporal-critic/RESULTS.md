# One preregistered causal-history critic — FAILED acceptance

Train-only experiment, 795 episodes, two unchanged family-disjoint OOF folds, seed1000, 1,600 updates per fold. CPU only, two Torch threads. No screen/confirm/public data read and no current-finalist/actor eligibility.

Preregistration SHA256: `42403fb28cdcc585f0797128d9c614784eec191ab61426ae3f5dd27d9f6e5b0c` (sealed before fitting).

| Metric | Frozen snapshot | Causal current + lag4/12 deltas |
|---|---:|---:|
| Global task-macro MAE | 0.07740851 | 0.07676651 |
| Failed-autonomous terminal50 macro MAE | 0.23397785 | 0.21015099 |
| Failed-autonomous terminal50 macro absolute episode bias | 0.22771627 | 0.19735563 |
| T1 normal oracle t47..58 positives | 495/600 (82.50%) | 326/600 (54.33%) |
| Failed-autonomous terminal50 positives | 4682/6150 | 4748/6150 |
| Twelve certified empty-retreat-window positives | 72/187 | 71/187 |

Global MAE improved0.83%, tail MAE improved10.18%, and tail absolute episode bias improved13.33%. However T1 normal support falls below both preregistered floors (60% absolute and baseline minus10percentage points). **Joint experiment acceptance is false.** The original frozen training MAE gate alone passes; its `viable=true` does NOT override the stricter experiment decision.

Positive failed-tail count increased despite lower value error/bias. Certified failed-retreat positivity barely changed. Therefore this single experiment does not resolve positive-conditioning conflation, and selecting by global MAE or tail MAE alone would conceal important support degradation. No hyperparameters were retried or adjusted after this result.

Validation: three causal/lag/episode-boundary tests passed; independent NumPy causal-feature reconstruction and saved-checkpoint inference matched all795 episode prediction arrays exactly (maximum absolute error0). All795 label arrays and per-task calibration thresholds were independently reconstructed, preserving terminal-aware50-step math and successful-correction-suffix forcing. Family fold isolation checked. Compilation and F/E9 lint passed.

Caveats: first-layer input width changed602→1786, total parameters213,193→516,297; same random seed does not make initialization capacity-matched. This comparison cannot causally attribute changes solely to temporal information. Short causal deltas also do not resolve all unobserved finite-horizon-clock ambiguity.

Artifacts: `preregistration.json`, `preregistration.sha256`, `fit.log`, `comparison.json`, `comparison.log`, `value/`. Original sealed code, features, labels, checkpoints and all policy benchmarks remain untouched. Stop condition reached: one complete fit and independent verification; rejected as the next accepted critic candidate.
