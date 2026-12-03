# Addendum 1 (2026-12-03 11:44 KST, before any diverse arm trained; diagnostic only, no gate)
- `probe_speed.py` (CPU): on 48 recorded T4 frames of B0's speed-1 Round13b rollouts (16 successful episodes, t = 0/60/120,
  random.Random(1000)), every arm predicts its chunk with the same flow noise (seeds 1000, 1001); RECAP arms under
  "Advantage: positive" and "negative", twins and B0 under the plain instruction. Speed = mean L2 norm of the per-step change
  of the 14 arm-joint targets. Reported: speed per arm/condition, ratios to B0, RECAP positive/negative ratio and
  recap-div positive / twin-div (frame bootstrap, 2,000 resamples, rng 1000).
- Expected if the text selects efficient behaviour: recap-div positive/negative > 1 with its lower bound above 1, and
  recap-mono positive/negative near 1 (smoke test on recap-mono, 6 frames: 1.002).
- Runs from `probe.bash` once the test starts (TEST in supervisor.log), at nice 10 beside the simulator.
