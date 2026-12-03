# Sequential mixed-teacher cache preflight (production disabled)

This local diagnostic reuses the parent sealed C947 schedule and existing
`nominal_cache` raw-data, prompt, RNG, physical hashing, and stock flow helpers.
It does not authorize a future run, modify an actor, or train a model.

## Actual execution

Three genuine original TRAIN frames (one B0/R3/R4 each) are produced sequentially
by their exact frozen CPU producing policies. Every entry binds the sealed
schedule, raw successful parent, hashes, native full 50-step horizon, exact
producer path/identity, teacher text, student positive text, and explicit T7
fallback flag. B0's teacher text is original; R3/R4 retain their actual deployed
positive conditioning. A fresh frozen R5 CPU forward then uses each cached
noise/time unchanged and the same normalized physical input, with positive
conditioning. Producer and student stock-loss reconstructions all have zero
maximum error. The reported flow distances are diagnostics, **not quality,
success-rate, causal retention, or improvement evidence**.

`cache/row-*/fields.npz` stores float32 noise, time, and producer velocity;
`metadata.json` binds their hashes and provenance. `index.json` supplies separate
receipts; `witness.json` seals its digest. Row directories are exclusively
created: a duplicate or interrupted prior write is rejected before model load.
Malformed receipt shapes/types/hex digests, changed arrays/metadata, wrong
producer/entry/text, padding/non-native/incomplete frames, and mismatched
physical student inputs fail closed. Reads can repeat; this is not a runtime
optimizer-consumption ledger. Missing or malformed metadata may raise a Python
exception rather than a normalized ValueError; it never yields a usable target.

The eight tests include real roundtrip, double writes, malformed receipts,
wrong entries, physical/prompt tampering, ordinary corruption, rehashed wrong
metadata binding, and the real no-recent-T7 fallback. Prior witness tests retain
the raw failed-parent and numeric/hash rejection coverage. No source outside
this directory was edited.

## Future boundary / missing work

This is deliberately restricted to the existing successful B0/R3/R4 bank and
its existing R5 student view. `PRODUCTION_ENABLED=False`; there is no production
entrypoint, optimizer, trainer integration, or automatic activation. Latest R5
TRAIN acquisition is not available to this demonstration and must not be
fabricated or replaced with heldout outcomes.

After the leader independently completes the scientific R5 rejection decision,
a **separately authorized and registered** future round would need:

1. Real latest-policy TRAIN rollout records with original-success distinction,
   producer identity, camera/state/action custody, and genuine native queries.
2. A newly sealed corpus/bank and task-balanced schedule, explicitly deciding
   missing-task fallback and historical coverage limits (old T5 has 152 eligible
   frames versus 150 scheduled old rows in the current proof).
3. Frozen per-row producer identity/path/text and flow RNG seed, plus a bound
   actual future student processor. Validate producing checkpoint and raw data
   before sequential extraction; do not infer producer from current student.
4. A new versioned cache namespace and independently sealed receipt index whose
   digest is pinned by the future run, not accepted from an untrusted sidecar.
   The demonstrated `produce(directory, schedule, entry)` and
   `consume(directory, receipt, schedule, entry, positive_student_batch)` provide
   the narrow interface shape; today's functions intentionally validate today's
   bank/producer set, not arbitrary new ones.
5. Trainer wiring and exact consumed-entry/update accounting, fail-closed resume
   semantics, approved retention coefficient, and tests for gradients/main RECAP
   semantics. Cache reads alone must not be reported as training exposure.
6. Full future validation/evaluation gates, independent of this CPU preflight.

## Reproduction / resource boundary

Source the existing lab-env.bash; from its lightwheel_rby1_transfer folder use
`./run_python.sh -B <this-directory>/preflight.py`, then `test_preflight.py`.
Set CUDA_VISIBLE_DEVICES empty, OMP_NUM_THREADS=2, OPENBLAS_NUM_THREADS=1,
MKL_NUM_THREADS=2, HF_HUB_OFFLINE=1, HF_DATASETS_OFFLINE=1,
TRANSFORMERS_OFFLINE=1, PYTHONDONTWRITEBYTECODE=1 and run with `nice -n 8`.
Writers are intentionally one-shot; rerunning preflight against existing cache
fails rather than overwrites. Tests are read-only apart from cleaned temporary
copies within this directory. No GPU, simulator, tmux, remote, official-output
access, or model mutation is involved. There is no package build for these
isolated Python files; runtime tests plus AST parsing provide validation.
