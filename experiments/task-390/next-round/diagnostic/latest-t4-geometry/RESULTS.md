# Latest T4 failed approach: measured regression and bounded geometry proxy

CPU-only TRAIN diagnosis for the already audited Round02 T4/4032 and 4034 failures. No Isaac launch, GPU use, new rollout, training data, registration change, or evaluation-outcome inspection. Existing R02 sources and execution remain untouched.

## Actual evidence

| Case | Takeover | Open-pregrasp rejected | Travel start → rejected | Regression | Measured-arm FK to recorded TCP |
|---|---:|---:|---:|---:|---:|
| T4/4032 | 206 | 254 | 108.819 → 97.420 mm | 11.399 mm | 0 |
| T4/4034 | 189 | 236 | 104.374 → 93.011 mm | 11.363 mm | 0 |

Both collectors recorded `drawer_stop=progress_regressed`, and stopped before closing to grasp/pull. The exact parent prefix is independently attested with replay error zero. The saved commands leave both fingers at ±45 mm throughout this interval. The 16D observation contains arm coordinates and grip signals, **not measured individual finger coordinates**.

The measured left-arm joint state reproduces the stored TCP through this approach exactly. Using these arms with a **45 mm proxy** finger aperture, the static authored-mesh convex envelope intersects left finger l2 with drawer front panel Collider4 during measured regression. The first sampled intersection is at t243 for 4032 and t225 for 4034. This resembles the earlier physically diagnosed panel approach, but is **not an actual contact-actor/force observation**.

The uncertainty matters: proxies at 35/40 mm do not produce that panel intersection; they instead touch the handle at the final approach. At 50 mm the panel intersection appears earlier. Thus the data does not justify inferring a measured contact from the commanded aperture.

## Same previously selected candidate, not a newly optimized controller

Tested exactly beta=40°, gamma=40°, offset from live recorded handle=[−20,−10,+10] mm, starting at each actual takeover. No parameter search or proposal change.

| Case | Endpoint IK error | Rotation error | Joint margin | Approach time estimate | Original actions remaining |
|---|---:|---:|---:|---:|---:|
| 4032 | 0.00553 mm | 0.0000146 rad | 0.474 rad | 5.65 s | 310 |
| 4034 | 0.89309 mm | 0.002891 rad | 0.459 rad | 5.68 s | 327 |

For both cases, **40/40 sampled approach poses clear at 40 mm and 45 mm aperture, with 2 mm convex-envelope inflation per shape**. Sampled closing initially contacts l2 on the handle at 25 mm, and both fingers on the handle at 5 mm; no drawer-panel intersection in these sampled closing configurations.

However, the unchanged candidate **fails the 50 mm aperture endpoint proxy** on l2/Collider4 (only 39/40 path samples clear). It is a plausible narrow nominal-aperture candidate, not a robust finger-state certificate. No actual candidate action or success has occurred.

## Verification and reproducibility

- `witness.py`: hashes each actual failed branch against its independent replay receipt; checks commanded aperture and held-open interval; measured FK mapping; static mesh-envelope intersections over the two actual failed approaches; fixed prior candidate with 40 path samples and aperture sensitivity.
- `witness.json`: complete evidence, raw per-sample hits, all measured travel, prior script/scene/runtime hashes.
- `test_witness.py`: **6 CPU tests passed** (`test.log`), including exact sources/zeros, raw regression recomputation, actual FK, contradictory aperture contact explanation, nominal/sensitivity distinction and unchanged original horizon.
- `run.log`: actual execution terminal output.
- Files are isolated under this diagnostic folder; no existing input was changed.

Run from the lab environment, with `CUDA_VISIBLE_DEVICES=""`, one BLAS thread, and `P/scripts:P/vla_lab/scripts` on `PYTHONPATH`: `./run_python.sh -B <this-folder>/witness.py` then `./run_python.sh -B <this-folder>/test_witness.py`. The witness writer refuses an existing output file; do not overwrite the sealed result.

## Gaps / recommended next boundary

An actual measured finger/contact replay is needed to identify the collision actor and validate this pose under the correct aperture. Neither computed joint margin nor static nonintersection proves force closure or success. Only left gripper fingers/palm/camera vs nine top-drawer shapes were screened: arm/cabinet, continuous swept volume, cooked collision geometry, dynamics, and physical correction are not certified. If a later separate training trial is authorized, retain the live guard and genuine original outcome, not this geometry proxy as a success label.
