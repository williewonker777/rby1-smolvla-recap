# Prospective B0 nominal-flow cache

This directory is **not an actor trainer, a production cache, or a launch authorization**. It implements the root-selected fixed extension: 0.1 × a frozen B0 velocity-field penalty on two separately accounted nominal observations per 1,500 ordinary RECAP updates. It does not change the main sampler or original labels. This is an extension, not a requirement attributed to the RECAP paper.

## Input and schedule contract

`eligible_cases()` independently reads the 117 actual original B0 autonomous successes (historical TRAIN 4000–4019, ten tasks) referenced by the sealed 874-episode corpus. It checks actual original manifests, success/stop rules, Parquet numeric equality and original policy provenance, and hashes the three videos, Parquet, execution and endpoint. No official outcomes or current acquisition cases are inputs.

`make_schedule(cases, teacher_binding(), sha(CORPUS))` constructs an in-memory deterministic 3,000-row schedule with exactly 300 auxiliary observations/task. Within task it chooses an eligible episode, then a genuine original 50-action decision observation with all 50 actual subsequent controls present. Thus this version intentionally samples no partial/padded chunks, and preserves the stock `actions_id_pad` mask (all false here); it does not pretend padded frames are valid. Sample identities include raw and prior-corpus episode identifiers, exact original frame, update and within-update slot.

The schedule RNG is independent of main training. Each row has a distinct flow RNG seed. `draw_flow` invokes the **actual pinned SmolVLA** noise and Beta(1.5,1.0) time samplers under a restored CPU RNG context; it does not hard-code the earlier witness's time. Noise/time are stored exactly for the student. They are CPU-generated even in a later GPU cache stage, so different devices reproduce the declared samples.

## Boundaries for leader integration

1. Before training, freeze the entire schedule JSON and its SHA under the leader's own prospective protocol. Call `verify_schedule(schedule, physical=True)` before a production teacher stage. No production schedule is written automatically here.
2. In a **separate serialized, metered** stage, construct `FrozenTeacher(schedule, device)`. This loads only canonical frozen B0 with its original instruction processor; it does not co-reside with the student. For update `u`, take `entries = schedule['entries'][2*u:2*u+2]` and call `evaluate(entries)`.
3. `cache_write(path, schedule, entries, batch, noise, time, velocity)` stores immutable arrays and metadata. Keep its returned `{arrays_sha256, metadata_sha256}` in the leader's immutable, complete 1,500-update cache ledger, together with the producer's actual command/meter, schedule SHA and final source SHA. The writer is a serialization primitive, **not** an independent proof that a supplied tensor came from B0; only the actual metered `FrozenTeacher.evaluate` producer plus ledger proves production.
4. Unload B0. At actor update `u`, use `raw_batch(schedule, entries)` and a **separate** positive-view processor. `model_batch` preserves the stock padding bridge. Never route auxiliary observations through the main `CountedProcessor` or replace main draw counters.
5. `cache_load(path, receipt, schedule, entries, student_batch)` checks the sealed cache/metadata hashes, teacher/schedule/paired-update identity, exact normalized non-language inputs (including action, dtype, images and padding), and the actual positive prompt. It returns detached stored velocity, noise and time on the student's device. Call `verify_schedule` once before use and retain the sealed source/normalizer checks in the surrounding actor registration.
6. `student_term(policy, batch, fields)` returns the **unweighted** masked field discrepancy, using only 16 physical axes. The leader applies 0.1 and commits separate auxiliary provenance after the actual optimizer step. This module neither calls backward nor steps an optimizer.

The auxiliary budget is **3,000 extra observations**, not 3,000 ordinary-main draws: report 24,000 main plus 3,000 auxiliary. Velocity storage is float32 and records the original field dtype; BF16→float32 conversion preserves its values. Arrays require finite native float32 noise/time and valid flow dimensions. Partial files cannot be silently resumed/overwritten.

## Validation

Run in the existing lab Python with `CUDA_VISIBLE_DEVICES=''`, this directory and existing `vla_lab/scripts`/`scripts` on `PYTHONPATH`:

```
./run_python.sh -B -m unittest -v test_nominal_cache
./run_python.sh -B /absolute/path/to/retention/verify_cpu.py
```

`verify_cpu.py` uses two actual scheduled original-success observations, loads only frozen B0 and the positive processor (not a student model), writes temporary cache files removed at exit, and saves only `cpu-witness.json`. It reconstructs the true stock flow loss, compares cached and fresh teacher fields, verifies unchanged global RNG and original/positive prompt roles, and rejects the original teacher prompt as a student. It does **not** generate the 1,500 production batches, train, simulate or claim improved control. An earlier witness is retained separately because an exact paired-update guard was added afterwards; the current witness binds the final module SHA.

Remaining leader gates: explicit corpus capacity/retention protocol, actual execution and validation of the separately implemented 1,500-update metered producer/ledger, sequential-gradient equivalence and one optimizer-step CPU test, actual metered student optimizer/memory smoke, canonical saved/reload parity, then unchanged teacher-free scientific evaluation. These are outside this slice.

## Metered production runner (implemented, not launched)

`cache_production.py` + `cache_production.bash` now provide the separate producer/ledger boundary. They are **not automatically invoked** by import, testing, or this handoff. Read-only preflight:

```
bash /absolute/path/to/retention/cache_production.bash --check-only
```

Leader-selected production command, after its remaining prerequisites:

```
bash /absolute/path/to/retention/cache_production.bash
```

This creates a fresh `retention/production/` with an immutable schedule and source/lineage registration, then invokes the existing `runstage.bash` in training mode under the shared single-GPU lock. The producer requires the real runstage/meter process ancestry, exact fresh command receipt and owned lock, **one visible GPU**, CUDA device 0, and a 7 GiB per-process allocator guard within the unchanged 15,000 MiB measured whole-device guard and 18 GB free-disk reserve. It does not train a student or fit a value model.

It writes exactly 1,500 paired fields and immutable per-pair JSON receipts. Only after the producer exits and the real meter seals does an independent CPU finalizer reread every field, metadata, pair receipt, timestamp, registered source and command/meter record. The final `production/cache-index.json` binds the entire 3,000-row schedule, B0 identity/normalizer, 1,500 step artifacts and producer/meter evidence. Missing, extra, partial, out-of-order, corrupted or over-cap records fail closed. A consumed registration, incomplete attempt or existing stage is never silently overwritten, retried or resumed. A finalization interruption can be inspected and explicitly finalized only if all original physical producer/meter evidence is already complete; the producer itself cannot run again.

Student-facing API:

```python
import cache_production
import nominal_cache

bundle = cache_production.load_complete()  # Full independent audit once, no GPU.
# bundle = {'root': Path, 'schedule': dict, 'index': dict}
row = cache_production.step_record(bundle, update_index)
# row = {'path': Path, 'receipt': {'arrays_sha256': ..., 'metadata_sha256': ...},
#        'entries': [exact slot 0, exact slot 1]}
raw = nominal_cache.raw_batch(bundle['schedule'], row['entries'])
student_batch = nominal_cache.model_batch(separate_positive_processor, raw)
fields = nominal_cache.cache_load(
    row['path'], row['receipt'], bundle['schedule'], row['entries'], student_batch)
loss = 0.1 * nominal_cache.student_term(student_policy, student_batch, fields)
```

The parent trainer must bind `cache-index.json` SHA in its own pretraining registration and keep provenance/gradient bookkeeping separate. `load_complete` is read-only; `step_record` refuses out-of-range updates and does not cycle the schedule.

`test_cache_production.py` uses only a shortened two-step **temporary CPU fixture with patched constants**: independent full seal/reload, exact step accessor, missing/extra artifacts, corrupted bytes, meter command/failure/cap, timestamp ordering, no direct producer/resume and no final-index overwrite all pass. The real CLI has no count/device override and requires 1,500 pairs and `cuda:0`. No fixture authorizes production or proves a CUDA runtime pass.
