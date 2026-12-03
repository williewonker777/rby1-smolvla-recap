# T4 at the true 200-control query: narrow geometry opportunity, not a new recovery

These are **untouched, failed TRAIN trajectories** from R4 (T4/4037 and /4038). Both full 516-control no-takeover replays match the parent arrays and have official-open false at the native 50-control decision at t200. Original travel is 111.206 and 114.287 mm. The old successful one-shot T4/4030 plan individually forbids both new start states: each exceeds its original ±2 mm calibrated travel neighborhood. Its source, guard and physical artifacts were left unchanged.

We evaluated exactly its previously successful grasp pose (40°/40°, live-handle offset −20/−10/+10 mm) at the archived t200 states. No pose search, no simulator start, no R5 evaluation input. Fixed 40-sample approach + original pre-state had no modeled left-hand/drawer intersection for **independent signed finger displacements 40–45 mm**, using a 2 mm-per-shape inflation. The model has two one-dimensional prismatic actuators; at each fixed arm pose the four independent aperture corners bound all intermediate configurations (tested affine). Extending to **50 mm** creates a modeled left-finger-l2/front-panel Collider4 intersection at the last approach pose in both scenes. The ranges are not interchangeable. The sampled closing poses only intersect the previously designated handle Collider1, not the front panel.

| TRAIN parent | Max sampled IK position error | Joint-limit margin at goal | Original controls remaining | Hypothetical reserve using original non-approach timing |
|---|---:|---:|---:|---:|
| T4/4037 @200 | 0.292 mm | 0.456 rad | 316 | 74 controls |
| T4/4038 @200 | 0.883 mm | 0.497 rad | 316 | 57 controls |

Timing uses the static planned approach count plus the historical successful pilot’s **143 actually observed non-approach controls**. This is a screening comparison, not an upper bound on dynamic timing. If R5 is scientifically rejected and a separate TRAIN proof is registered, **4037** is the first candidate because it is closer to the historically validated travel and has more timing reserve. Do not immediately run 4038 as a substitute if 4037 yields a real failed attempt.

The admission-only module and six CPU tests exercise exact 200-step prefix, full pre-state/drawer history, original timing, and refusal without both **live measured** signed finger positions from the simulator. Existing files record the ±45 mm actuator targets and a command bit, **not measured finger displacement**. Mock finger reads in the tests are not evidence. Even narrow admission would need a separate registered collector, full live collision/regression aborts through approach/close, unchanged official success, a no-reset measured endpoint, and independent receipt validation. Only a physical success can yield new positive data. This subset check does not cover surrounding furniture, unsampled arm poses, actual contact forces, or the full dynamics.

Files: inputs.json → static-clock-geometry.json → interval-corner-audit.json → measured-history-timing-screen.json → admission-tests.log. The earlier JSON serialization-only failure is archived, not substituted for a result.
