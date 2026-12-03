# Prospective Round03 policy-only evaluation

This directory is a new, isolated evaluator for the single final frozen Round03 actor. Nothing here replaces any earlier candidate, source seal, trial or evaluation rule. Merely having this code is not registration or completion evidence.

## Commands (leader only after the real actor finishes)

```bash
bash round-03-evaluation/run.bash --check-only  # CPU, read-only, missing evidence exits 3
bash round-03-evaluation/run.bash               # explicit register/serial simulation/final independent audit
bash round-03-evaluation/audit.bash             # CPU, read-only same-native-goal completion evidence
```

Run these from `task-390-recap-iterations/`, or use absolute paths. Existing complete evaluation groups are re-audited; partial groups are never replayed, overwritten or substituted. Terminal scientific and operational results are distinct. `evaluate.py audit-result` is a read-only result reconstruction; scientific failures are independently recomputed, not inferred from missing processes or score summaries.

## Frozen scientific shape

1. Require the actual `actor-train-audit.json` equal to a fresh `verify_actor_stage.material('train')`, plus the full `run_actor.inputs()` corpus/value/cache/anchor checks and the independent 16-step optimizer/memory/save-reload smoke. Require 24,000 main draws, 3,000 auxiliary draws, a true new physical recovery actually consumed, canonical B0 normalization and the final deployed-weight identity. Re-audit all 50 parent and registered child sources.
2. Fresh registered development: 9370–9373 × T1–T10, each for candidate/R1/B0 (120 episodes). This is selection only: candidate must strictly exceed R1 and be at least B0.
3. Fresh paired confirmation: 9520–9539 × T1–T10 per policy (600 episodes). Same task-stratified 10,000-replicate bootstrap, seed 1000. Candidate must gain at least 5 percentage points vs R1 with lower95 > 0, and not lose point estimate vs B0 with lower95 > −5.
4. Only after complete confirmation passes: candidate’s unchanged canonical 100000–100049 × T1–T10 public reference (500 episodes). Report, never tune/select from it.
5. `audit_completion.py` independently rereads all 1,220 actual traces/70 metered groups and reconstructs the confirmation result with the original `verify_promotion.paired`. It does not create missing readiness reports or infer success from the existence of a completion file.

The new seed scanner reads declarations/seed fixtures only, not historical official per-case outcomes. It preserves nested `*_seeds: {task: [ids]}` reservations and requires both earlier registered iterations to be checked. It rescans for collisions after registration as well as hashing pre-existing declarations. Final filenames intentionally use `evaluation-contract.json`; no TRAIN seeds are newly reserved here.

## Execution safety

- Same immutable official evaluator, simulator scenes, camera interfaces, original success/horizons, 15 Hz, 50-action chunk/replan and canonical baseline trees.
- One existing `runstage.bash` metered lane; original shared lock, 15,000 MiB peak cap and disk reserve remain enforced there.
- Each exact command, actual meter and physical array/JSON artifact tree is hash-bound, with registration → meter → completion ordering. Downstream trials must be later than the actual passing upstream report/readiness artifacts.
- No relabeling, human control, automatic weight promotion, upload, real robot, Git/GitHub operation, or model replacement.

## Validation and limitations

CPU tests cover canonical source/baseline preservation, fresh declarations, missing actor/completion, exact bootstrap and threshold boundaries, synthetic physical traces/receipt hashes, resource/command/timestamp mismatch, partial restart refusal, and independently reconstructed final-report chains. Synthetic fixtures prove auditing behavior, not physical task success.

At implementation handoff, no evaluation registration or simulator output was created. Both actual missing-actor preflight and incomplete-completion check return 3. A future real policy must still pass every physical and statistical gate; the prospective implementation makes no performance claim.
