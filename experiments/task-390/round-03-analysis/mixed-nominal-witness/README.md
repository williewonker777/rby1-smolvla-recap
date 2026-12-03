# Mixed producing-policy nominal CPU witness

This is TRAIN-only feasibility evidence, **not a trainer, activation decision,
new evaluation, or improvement claim**. No simulator, optimizer, GPU, heldout
files, remote operations, or modifications to existing sources were used.

## Method and actual result

`witness.py bank` binds actual sealed C947 to original successful autonomous
parents by original manifest SHA, producer identity, task/seed, and exact raw
state/action numeric SHA. All three video files, raw controls, terminal,
Parquet, and manifest are hashed. Historical merged corpus paths are joined
numerically to their original raw parent, not treated as literal path aliases.
Only query frames `0,50,...` with at least 50 genuine preterminal controls are
eligible; neither corrected successes nor padded endings are admitted.

The bank contains 117 B0 families/721 frames, 21 R3 families/135 frames, and 22
R4 families/147 frames. B0 covers ten tasks; recent sources cover nine (no T7).

The frozen 1500-update, two-slot schedule uses 150 task-balanced pairs per task:
slot 0 is historical B0, slot 1 is genuine recent except **150 explicitly
marked B0-for-T7 fallback rows**. Actual counts: B0 1650, R3 636, R4 714.
Within each task/lane, shuffled family round-robin exposes every family before
its second frame, and exhausts the eligible frame bank before repeating.
All 282 recent frames and all 43 recent families are sampled. Historical
coverage is **719/721**, not 721: T5 has 152 frames but its old slot has a fixed
150-row quota. All 117 historical families are sampled. T7 fallback is not
counted as recent evidence. This scheduling choice is for proof only and has
no loss coefficient or authorization to train.

`witness.py cpu` loads the exact separately bound B0, R3, and R4 producer in
CPU eval mode with all parameter gradients disabled. One frozen-schedule row
per producer is decoded using the existing `nominal_cache.raw_batch`, including
its raw numeric/Parquet frame alignment assertions. Producer preprocessing is
compared to the actual R5 positive deployment processor: all normalized
non-language tensor keys, dtypes, devices, and values must be identical.
B0 uses original task text; R3/R4 use their deployed positive task conditioning.
R5 always uses positive conditioning. There is no manual double annotation.

Actual stock native noise/time are sampled with isolated per-row RNG; the
frozen producer forward exposes its velocity through the existing flow helper.
For all three real rows, reconstructing `(noise - prepared_action - velocity)^2`
exactly matches stock forward losses (maximum error **0.0**). Identical physical
input digests and noise/time/velocity hashes are in `witness.json`.
**R5 weights were not loaded or forwarded**: this proves the matched R5 input
view and producing-teacher target feasibility, not student performance, a
retention-loss gradient, training execution, or whole-bank model inference.
The shared noise/time are available to a future paired student forward; none
was performed here.

## Reproduce

From `<WORKSPACE_ROOT>`, source
`agent-workflow/local/workspaces/task-387-rby1-smolvla-recap/lab-env.bash`, then
use its `lightwheel_rby1_transfer/run_python.sh -B` with this directory's
`witness.py bank`, `witness.py cpu`, and `test_witness.py`.
Run with `CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1`, `nice -n 8`.
Evidence writers deliberately use exclusive creation: existing sealed JSON
is never overwritten. Read-only tests may be repeated independently.

Nine unit tests cover deterministic pairing, off-grid/incomplete chunks,
fabricated T7 fallback, wrong producer, premature family/frame repeats,
failed/source/hash mismatches, wrong prompt and altered physical views, and
actual CPU proof linkage. `tests.log`, `bank.log`, and `cpu.log` preserve actual
output. No package build is applicable to these isolated Python diagnostics;
AST syntax validation supplements runtime/unit validation.
