# Mixed-producer schedule adapter — CPU data-only preflight

No live R5 acquisition, official outcomes, model loading, optimizer, GPU,
simulator, remote, registration, or automatic consumption is used. Changes are
confined here. This is a future-interface demonstration, not a training run.

## Design / actual archived proof

`adapt()` revalidates the archived 160 original TRAIN successes against their
physical raw manifests, arrays, and hashes and leaves the sealed 947-row corpus
unchanged. Success selection affects only this separate nominal auxiliary bank;
failures and corrections remain in the main corpus, with no relabeling.

The fixed schedule has 1500 updates × 2 rows: one B0 historical slot and one
recent slot for the same task, 150 pairs/task. Recent means available original
successes from R3/R4 and, only through the strict future interface, R5. A task
with no recent originals falls back explicitly to B0. Absence of any particular
recent producer is separately reported even if another recent source exists.
T7 therefore has 150 explicit fallback rows in the archived demonstration;
it is **not hardcoded** to fallback if genuine future T7 successes become available.

Within each task/lane, active producers are round-robin shuffled, then families
round-robin shuffled; each family contributes one shuffled genuine full native
frame per pass. Entire frame-bank exhaustion precedes frame repeats. The first
producer pass covers available producers before repeats; the first family pass
covers families before repeats, subject to the 150-row quota. Full bank inventory
and actual unique/family coverage and overflow are reported, not assumed.

Only frames `0,50,...` with 50 real preterminal controls remain eligible; an
earlier off-clock recovery point cannot be inserted. Every row carries exact
producer checkpoint path/identity and deployed teacher text, positive student
text, and isolated flow RNG seed. B0 teacher uses original text; R3/R4/R5 use
actual positive conditioning. Index/update/slot/case_index/frame/flow_rng_seed
remain compatible with the prior raw_batch/draw_flow interface shape.

Actual archived proof: all 282 recent frames, all 43 recent families; historical
719/721 frames and all 117 families. T5 has 152 old frames but a 150-row old
quota, so two unsampled frames are explicitly reported. Source draw counts are
in witness.json. No R5 original has been read or invented. Tests include the
real archived failed-original rejection, changed text/numerics, off-clock and
duplicate entries, missing/fallback reporting, deterministic quotas/producer
identities/noise seeds, preserved corpus, and rejected incomplete/unsealed or
wrong-producer future envelopes.

## Strict future interface (not exercised on live R5)

`adapt(envelope=path, expected_sha256=independently_pinned_digest)` first validates
the existing archive and then invokes `future_r5` with the archive's exact R5
binding. It does not discover paths, poll acquisition, or select its own seal.
An external authorized stage must build the envelope **only after all 50 R5
TRAIN originals are completed and sealed**, using this schema:

- `kind`: `sealed-r5-train-originals-v1`
- `production_complete`: literal true; `split`: `train`; `producer`: `R5`
- `policy`: exact bound R5 policy identity dictionary from the archived witness
- `originals`: exactly one entry for every T1–T10 × seed 4040–4044, including failures
  - `task`, `seed`, `parent`, `success_original` (literal Boolean), `manifest_sha256`
  - successful originals additionally have `case`, matching the existing case
    schema: producer/task/seed/parent, instruction, full frames list,
    original_preterminal_actions, numeric_sha256, input_sha256 for manifest,
    execution, terminal, Parquet, and all three recorded videos.

Every original manifest must match the sealed entry, original success flag,
TRAIN split, autonomous source, native n_action_steps, and producing policy.
Every success's complete case is physically revalidated. Failure rows remain
in `future_originals.originals`, but never enter the success bank. The original
947-row corpus digest and all 50 envelope rows are retained/referenced, not
rewritten as a new falsely successful corpus.

### Remaining gates / compatibility limits

No valid complete R5 envelope is available to this lane; only reject-path tests
were run for that interface. It needs a real all-50 sealed integration test before
use. The envelope is a narrow external input contract, **not** an assertion that
the acquisition currently emits that schema. No new checkpoint is loaded or its
weights rehashed here: producer paths/identities are bound metadata; the teacher
cache must revalidate actual policy files before inference as before.

The previous preflight cache deliberately pins its old corpus and R5 student;
it must not auto-consume this new schedule. A separately authorized future
cache must pin this adapter output/digest, include R5 in producer verification,
retain positive student physical/noise/time equality checks, and use a separately
sealed receipt index plus exact training consumption ledger. A future student
processor identity also needs binding; the schedule text alone does not provide
normalization verification. This adapter does not choose loss weights, launch
training, establish scientific rejection, or claim improvement.

## Validation

Use the existing lab-env.bash and lightwheel_rby1_transfer/run_python.sh -B
with adapter.py (exclusive witness output) and test_adapter.py. OMP=2,
OPENBLAS=1, MKL=2, CUDA_VISIBLE_DEVICES empty, PYTHONDONTWRITEBYTECODE=1.
Only numpy and Python stdlib are imported. AST parsing supplements actual
runtime tests; no package build applies to these isolated data scripts.
