# R5 matched nominal TRAIN retention — mixed result

**No general retention improvement is supported.** R5 reduces action imitation error on the 20 archived B0 successes but increases it on both newer successful TRAIN groups. This is a paired action diagnostic, not rollout success or a causal ablation of the nominal-flow extension. R5 also incorporated new data and refitted value targets.

## Primary: equal-task macro, first 25 arm RMSE (rad)

| Successful TRAIN group | Parents / tasks | R4 | R5 | R5 − R4 | Relative |
|---|---:|---:|---:|---:|---:|
| archived_B0_success | 20 / 10 | 0.04901022 | 0.04361605 | -0.00539416 | -11.01% |
| latest_R3_success | 21 / 8 | 0.03404193 | 0.03950107 | +0.00545913 | +16.04% |
| latest_R4_success | 22 / 8 | 0.03834389 | 0.04402194 | +0.00567805 | +14.81% |

## Secondary metrics

| Group | First 50 arm R4 → R5 (rad) | First 25 gripper mismatch R4 → R5 | First 50 gripper mismatch R4 → R5 |
|---|---:|---:|---:|
| archived_B0_success | 0.05279582 → 0.04488277 | 0.00925000 → 0.00900000 | 0.01250000 → 0.01150000 |
| latest_R3_success | 0.03434870 → 0.03915770 | 0.00328125 → 0.00406250 | 0.00705729 → 0.00854167 |
| latest_R4_success | 0.03796880 → 0.04539587 | 0.00316667 → 0.00301042 | 0.01683333 → 0.01919271 |

## Evidence and limits

- Immutable cases.json was written before sampling. Exact archived 41 parents, their two original 50-control grid frames, and noise seeds 3119/7231 are unchanged. All 22 newer R4 original successes are a separate group; no synthetic observations or padded command targets.
- 63 TRAIN parents / 126 distinct observations. 340 newly sampled CPU 50×16 chunks (252 R5 + 88 latest-parent R4); 492 SHA-bound archived B0/R3/R4 chunks reused, total 832. All new chunks finite and hash-checked; archive metrics independently replay to 1e-14 tolerance.
- Macro averaging is task-first within each group (10 / 8 / 8 tasks), never pooled across missing tasks. First 14 dimensions are arm radians; final two grippers are thresholded at >0.5 exactly as archived.
- Seven CPU unit/protocol/output tests pass; independent NumPy RMSE macro calculation and complete audit replay pass. Source syntax parses. CPU inference and independent audit exit 0. No compiled component changed; build/typecheck not applicable.
- Neither official current evaluation cases nor outcomes were read. This diagnostic uses TRAIN data, can reflect training overlap, does not show closed-loop success or isolate the extension causally, and must not justify promotion.
- Initial sampler import failure occurred before inference; explicit repository processor PYTHONPATH fixed it without source/protocol changes. Both logs retained. See COMMANDS.md.

## Hashes

- `cases.json`: `3a2071e9fe9c0a7bea0a84197cbde24b63ad95152d685100870a183539bc9531`
- `cpu-actions.npz`: `907b15337e74061f1ef2fda3f6125288d92cd5ccbe0d95b87a8d6032898bbcb4`
- `sampling.json`: `31b9fc017b296ab413af89507dfef49e998879f7e4cee1548745ad741c5adad2`
- `audit.json`: `042f802c46d18691ab2700dc483394644d08767ca29839a392c96e0665bcb9e2`
- `probe.py`: `a29709a05d73e5fd3df35ef2bb81877cb29ca0d15446377cc6c58a9d1bd500e6`
- `test_probe.py`: `32e1f16e5095c4ac1185a8196df048222876ee746493f388e3184ebc13d67cb9`
- `tests-final.log`: `9391c72e1c9532c08d3fd142039f064672058cda67be5ff1b971589ee47b8218`
