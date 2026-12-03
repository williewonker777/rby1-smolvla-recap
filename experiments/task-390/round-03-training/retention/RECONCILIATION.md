# Specific completed-cache timestamp reconciliation, v1

This audit adapter addresses **only** the already completed B0 nominal cache whose original registration SHA is `da571ec1b11eea10832c2e88b005b5e9903ed6a24c2bc9d9f753ff8185bf05be`. No teacher, model forward, GPU stage or optimizer is executed by this module. No original source, registered file, array, metadata, receipt, file timestamp or meter is changed.

The original strict auditor found three per-step receipt filesystem modification times slightly preceding the receipt's recorded logical completion time. The measured facts do not prove the filesystem/kernel mechanism. The narrow adapter does not replace that rule with a general clock-skew tolerance:

| Original update | Recorded completion minus receipt file mtime |
| --- | ---: |
| 799 | 20,051 ns |
| 818 | 55,649 ns |
| 850 | 84,819 ns |

Only those **exact update IDs, original nanosecond times and content digests** are accepted. All must still exist exactly, and all are below 100,000 ns. Every other step retains the original ordering without tolerance; an additional one-nanosecond discrepancy fails. Changed content, a different delta or disappearance of an original discrepancy also fails. The adapter adds strict logical previous-completion → next-start ordering, while retaining the original previous-file-mtime → next-start relation and every other original lineage, time, hash, array, source, meter and capacity check.

Original producer, registration, schedule, start receipt, command and meter are pinned by their known hashes; the independently saved clock witness is bound at SHA `91829f97cfab6dfe113eb99397a3079bc9a00ace60ff4501013d3a2cedfedbc8`. `cache_production.verify_registration()` still checks all originally registered source, B0 model/normalizer, nominal-source files and deterministic schedule. All 1,500 pairs, their 4,500 array/metadata/receipt files, original GPU completion and actual meter are independently reread.

## Interfaces

- `reconcile_v1.audit(root=cache_production.DEFAULT_OUTPUT)`: read-only complete audit; returns the usual root/schedule/index bundle but writes nothing.
- `reconcile_v1.finalize(...)`: after leader review, creates **only a previously absent** `production/cache-index.json`. Never overwrites an index or invokes production.
- `reconcile_v1.load_complete(...)`: requires the named flag below, reruns the complete read-only audit and requires exact final-index equality.
- Existing `cache_production.step_record(bundle, update)` and `nominal_cache.cache_load` remain unchanged and use the same per-step receipts.

The index adds:

```
"filesystem_timestamp_reconciliation": "exact-three-receipt-mtime-v1"
```

and `reconciliation_evidence`, binding exact anomalies, original evidence hashes, the supplemental witness and the new audit-source SHA. The parent must require this explicit flag and bind the finalized index in the student's registration.

Using the existing lab Python and CPU-only environment:

```
./run_python.sh -B /absolute/path/to/retention/reconcile_v1.py check
# Only after leader review:
./run_python.sh -B /absolute/path/to/retention/reconcile_v1.py finalize
./run_python.sh -B /absolute/path/to/retention/reconcile_v1.py verify
```

Eight CPU tests include the full real 1,500-pair read-only audit and before/after content hash, file-size and mtime snapshots of all original cache files. The finalize/load test uses a temporary mocked fixture only. **No real index was finalized during implementation or testing.**
