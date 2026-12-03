# Read-only cumulative physical custody preflight

No corpus, capacity contract, enrollment, optimizer or simulator is created.
No incomplete live acquisition or held-out outcomes are opened. All commands
produce diagnostic stdout only; supplied capacity authority is read-only.

## Input and scope

- The future mode first requires the complete Round04 original cohort, replay
  index and replay scope. Missing terminal files fail before opening any live
  receipt, intent, raw episode or importing the physical lane.
- Only the fixed R5 source and original 4040–4044 balanced TRAIN family set are
  accepted by the pinned acquisition/replay modules. Existing complete immutable
  receipts are independently reconstructed from raw files, not trusted flags.
- Registration/source/policy/scene/control hashes and all existing declared
  source hashes are checked. This custody path deliberately does not invoke
  acquisition.verify(), its freshness scan, or any rejection/evaluation method:
  deliberate same-family descendants are not new autonomous seed reservations.
  Original scientific gate execution remains a prerequisite of those already
  sealed acquisition/replay registrations, not a source of training samples.
- Every task's original command/meter and full numeric capture is reaudited.
  Every genuinely failed original has exactly one ordered replay decision,
  including unsuccessful changed attempts and no-takeover duplicates.
- The unchanged physical verifier reconstructs actual failure trigger,
  preserved parent prefix, altered targets, controller ownership, success latch,
  camera/video and numeric/terminal provenance. A saved flag cannot relabel it.

## Cumulative row rules

All historical C947 rows are preserved exactly in content and order, with only
calibration=false. Append all 50 true originals in fixed task/seed order; only
these originals are calibrators. Append each genuine changed branch in original
ledger order, same family as its failed parent, success truth unchanged.
Successful changed branches can train actor/critic; failed changed branches are
value-only. No-takeover rows remain external raw evidence and enter neither.
No source is removed or selected to fit a capacity cap. Every appended row keeps
actual immutable physical provenance, hashes, instruction and trajectory bounds.

## Capacity is not implicit

The inherited capacity file is bound to C947's recorded hash. Even with zero
new changes, 947+50=997 exceeds seven inherited per-task bounds and the old
Round03-specific registered source bound. The completed new ledger will need
exactly 997 plus every genuine changed branch, at most1047 for this lane alone.
Older-family optional pilots are not silently included in this adapter.

The future diagnostic reports exact required total/per-task limits after all
originals/replays finish. It cannot enroll data. A separate caller may supply an
explicit new capacity JSON for validation through --capacity-contract, with:

- kind: round04-cumulative-capacity-authorization-v1
- bindings: exactly the diagnostic's prior_corpus_sha256, cohort_sha256,
  index_sha256, acquisition_registration_sha256 and replay_scope_sha256
- no_prior_trajectory_deletion: true
- all_latest_parents_and_changed_branches: true
- max_distinct_changed_branches_per_parent: 1
- latest_parents_per_task: 5
- max_train_episodes: integer meeting the actual full ledger total
- max_per_task: all ten integer bounds meeting actual full ledger counts

This directory provides no capacity JSON and grants no permission by arithmetic.
Even a validated supplied contract causes no output corpus, launch or enrollment.
Omitting authority returns diagnostics only; authorize_capacity(None, ...)
explicitly raises, preventing a caller treating old caps as new enrollment rights.

## Commands

Read-only archived proof, safe before current acquisition is finished:

    bash .../round-04-analysis/cumulative-custody-preflight/run.bash archive-witness

After the entire new cohort and replay index are independently sealed:

    bash .../round-04-analysis/cumulative-custody-preflight/run.bash future-preflight

With a separately established explicit capacity contract, validate its scope:

    bash .../round-04-analysis/cumulative-custody-preflight/run.bash future-preflight --capacity-contract /absolute/path/to/explicit-capacity.json

## Validation

Six CPU tests use clearly synthetic ledger records to reject prior row mutation,
reordering/drop, incomplete balanced parents, forged successes, unchanged targets,
no-takeover enrollment, duplicate branches, wrong families and inadequate/
misbound capacity. An incomplete future lane opens no live files or modules.

The actual archived proof re-audits old R4 50 originals and all28 replay decisions,
then combines874+50+23 and exactly reproduces every accepted C947 row. Five real
no-takeovers remain excluded. All numeric/camera/terminal and physical/meter
receipts are checked with the unchanged helpers. This is proof of source custody,
not a new R5 collection or policy improvement result.

Current future complete-ledger behavior cannot be demonstrated before those
physical artifacts exist; no current live cohort was used as a substitute.
