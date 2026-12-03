"""One fixed, separately authorized TRAIN-only prior-ensemble/fresh critic blend."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent
sys.path.insert(0, str(TRAINING / "value"))

import numpy as np
import fit_primary as primary
from value_common import E, N, need, sha, load, write, binding
from projected import project, summarize, verify_folds, may_publish, CHECKS
from iter_recap_value import fold_for

CORPUS = TRAINING / "corpus.json"
CACHE = TRAINING / "value-features"
PRIMARY = TRAINING / "primary-value"
OUTPUT = TRAINING / "fixed-equal-value"
CONTRACT = "value-contract.json"
METHOD = "fixed_equal_prior_ensemble_and_fresh"
PRECHOICE = TRAINING / "round03-fixed-equal-prechoice.json"
PRECHOICE_SHA = "308a4faa47db3a9da5334e3e0098cb7b6205599547d581d803e6905f8dce5eb9"
MEMBERS = (
    E / "followup/snapshots/appliances-three-audits/projected-fit",
    N / "value",
)


def binding_hashes():
    paths = [HERE / name for name in ("fixed_equal.py", "run.bash")]
    paths.append(PRECHOICE)
    paths += [PRIMARY / name for name in
              ("value-contract.json", "fit-receipt.json", "verification.json",
               "baseline-reconstruction.json", "raw/raw-report.json", "raw/raw-diagnostics.npz")]
    paths += [CORPUS, N / "value-selection.json", N / "value-ensemble/value-report.json",
              N / "value-ensemble/value-labels.npz", N / "value-ensemble/verification.json"]
    paths += [root / "raw/raw-report.json" for root in MEMBERS]
    paths += [root / "raw" / f"value-fold-{fold}.pt" for root in (*MEMBERS, PRIMARY) for fold in (0, 1)]
    return {str(path): sha(path) for path in paths}


def validate_failure(receipt, proof, count):
    """Only completed, independently reproduced rejection opens this method."""
    need(not may_publish(receipt) and receipt["checks"]["full_cohort"] is True
         and receipt["episodes"] == count and receipt["common_episodes"] == 874
         and receipt["eligible_for_round3_training"] is False
         and proof["verified_episodes"] == count
         and proof["exact_gates"] is True and proof["exact_projected_predictions"] is True
         and proof["exact_reconstructed_labels"] is True
         and proof["max_checkpoint_prediction_error"] == 0.
         and proof["family_nonmembership_checks"] == count
         and proof["eligible_for_round3_training"] is False
         and proof["selection_eligible"] is False,
         "not a complete independently verified scientific primary failure")


def check(rebuild_physical=True):
    """No blend predictions, contract, registration, optimizer or output writes."""
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only blend: GPU must be hidden")
    prechoice = load(PRECHOICE)
    need(sha(PRECHOICE) == PRECHOICE_SHA
         and prechoice["kind"] == "round03-value-fixed-combination-hypothesis-v1"
         and prechoice["actual_corpus_sha256"] == sha(CORPUS)
         and prechoice["primary_scientific_failed_sha256"] == sha(PRIMARY / "fit-receipt.json")
         and prechoice["prior_selected_choice_sha256"] == sha(N / "value-selection.json")
         and prechoice["fresh_primary_weight"] == .5
         and prechoice["selected_prior_components_weights"] == [.25, .25]
         and prechoice["one_weight_choice_only"] is prechoice["nine_original_gates_unchanged"] is True
         and prechoice["not_actor_authorization"] is prechoice["train_only"] is True
         and prechoice["uses_no_policy_evaluation_or_other_hidden_outcomes"] is True,
         "missing or changed prospective fixed-weight prechoice")
    if rebuild_physical:
        corpus, prior, old_root, old_report = primary.check(CORPUS)
    else:
        # Narrow metadata inspection for unit tests only; never called by production.
        from value_common import baseline
        corpus, prior = load(CORPUS), load(N / "corpus.json")
        old_root, old_report = baseline()
    receipt, proof, spec = [load(PRIMARY / name) for name in
                             ("fit-receipt.json", "verification.json", "value-contract.json")]
    count = len(corpus["episodes"])
    validate_failure(receipt, proof, count)
    need(spec["source_sha256"] == primary.source_hashes()
         and spec["corpus_sha256"] == receipt["manifest_sha256"] == sha(CORPUS)
         and spec["baseline_report_sha256"] == receipt["baseline_report_sha256"] == sha(old_root / "value-report.json")
         and spec["baseline_labels_sha256"] == sha(old_root / "value-labels.npz")
         and receipt["preregistration_sha256"] == sha(PRIMARY / "value-contract.json")
         and proof["fit_receipt_sha256"] == sha(PRIMARY / "fit-receipt.json")
         and proof["baseline_reconstruction_sha256"] == sha(PRIMARY / "baseline-reconstruction.json"),
         "primary rejected-fit provenance differs")
    need(not any((PRIMARY / n).exists() for n in ("value-report.json", "value-labels.npz", "selection.json")),
         "contradictory accepted primary")
    need(load(PRIMARY / "baseline-reconstruction.json") == dict(
        actual_selected_ensemble=True, family_nonmembership_checks=1748,
        max_prediction_error=0., verified_episodes=874), "prior shared874 not reconstructed")
    for path, digest in receipt["raw_checkpoint_sha256"].items():
        need(sha(path) == digest, "fresh primary checkpoint drift")
    raw_report = load(PRIMARY / "raw/raw-report.json")
    verify_folds(corpus["episodes"], raw_report)
    need(raw_report["updates_per_fold"] == 1600 and raw_report["seed"] == 1000,
         "fresh critic training shape changed")
    return corpus, prior, old_root, old_report, raw_report, receipt


def read_primary(episodes):
    with np.load(PRIMARY / "raw/raw-diagnostics.npz", allow_pickle=False) as z:
        need(set(z.files) == {f"values_{i}" for i in range(len(episodes))}, "raw prediction key population differs")
        result = {}
        for e in episodes:
            i = e["episode_index"]
            value = z[f"values_{i}"].copy()
            need(value.shape == (e["preterminal_actions"] + 1,) and np.isfinite(value).all(),
                 "incomplete fresh primary predictions")
            result[i] = value
    return result


def load_older_models(selected_report, all_episodes):
    import torch
    from torch import nn

    torch.set_num_threads(2)
    models = {}
    for root in MEMBERS:
        report = load(root / "raw/raw-report.json")
        for fold in (0, 1):
            docs = [r for r in report["folds"] if r["fold"] == fold]
            need(len(docs) == 1, "older constituent fold missing/duplicated")
            doc = docs[0]
            training, heldout = set(doc["train_families"]), set(doc["test_families"])
            need(training.isdisjoint(heldout) and all(fold_for(f) != fold for f in training)
                 and all(fold_for(f) == fold for f in heldout), "older constituent family leakage")
            for e in all_episodes:
                if fold_for(e["family"]) == fold:
                    need(e["family"] not in training, "older model trained on the requested family")
            path = root / "raw" / f"value-fold-{fold}.pt"
            need(selected_report["ensemble_checkpoint_sha256"][str(path)] == sha(path),
                 "wrong selected older constituent checkpoint")
            saved = torch.load(path, map_location="cpu", weights_only=False)
            model = nn.Sequential(nn.Linear(602, 256), nn.ReLU(), nn.Linear(256, 128),
                                  nn.ReLU(), nn.Linear(128, 201))
            model.load_state_dict(saved["model"])
            model.eval()
            need(saved["mean"].shape == saved["std"].shape == (602,)
                 and torch.isfinite(saved["mean"]).all() and torch.isfinite(saved["std"]).all()
                 and (saved["std"] >= .01).all(), "invalid older normalization")
            models[root, fold] = model, saved["mean"], saved["std"], training | heldout
    return models


def physical_feature(e):
    with np.load(CACHE / f"{e['episode_index']:04d}.npz", allow_pickle=False) as z:
        need(str(z["binding"]) == binding(e) and z["x"].dtype == np.float32
             and z["x"].shape == (e["preterminal_actions"] + 1, 592)
             and np.isfinite(z["x"]).all(), "physical feature-cache binding differs")
        return z["x"].copy()


def infer_older_new(e, models):
    """Only fresh families can reach older-model inference in this fallback."""
    import torch

    need(e["episode_index"] >= 874 and 4035 <= e["seed"] <= 4039,
         "older inference is restricted to the genuinely new TRAIN rows")
    x = physical_feature(e)
    task = np.zeros((len(x), 10), np.float32)
    task[:, int(e["task"][1:]) - 1] = 1
    tensor = torch.from_numpy(np.concatenate((x, task), axis=1))
    values, clip_counts = [], []
    for root in MEMBERS:
        model, mean, std, all_known_families = models[root, fold_for(e["family"])]
        need(e["family"] not in all_known_families, "new TRAIN family was already seen by older critic")
        with torch.no_grad():
            raw = (model((tensor - mean) / std).softmax(-1) * torch.linspace(-1, 0, 201)).sum(-1).numpy()
        value, _, clips = project(raw, e)
        values.append(value)
        clip_counts.append(clips)
    return .5 * values[0] + .5 * values[1], clip_counts


def fixed_blend(prior_projected, fresh_raw, episode):
    prior_projected = np.asarray(prior_projected, dtype=float)
    fresh_projected, _, clipped = project(fresh_raw, episode)
    need(prior_projected.shape == fresh_projected.shape and np.isfinite(prior_projected).all(),
         "incomplete selected prior predictions")
    lower = -1 + np.arange(len(prior_projected)) / (2 * episode["horizon"])
    need(np.all((prior_projected >= lower) & (prior_projected <= 0)), "selected prior violates legal support")
    mixed = .5 * prior_projected + .5 * fresh_projected
    need(np.all((mixed >= lower) & (mixed <= 0)), "fixed blend violates legal support")
    return mixed, clipped


def blend_predictions(corpus, prior, old_root, old_report, fresh):
    es = corpus["episodes"]
    models = load_older_models(old_report, es)
    result, clip_counts = {}, [0, 0, 0]
    need(len(prior["episodes"]) == 874 and len(es) > 874, "wrong shared/new boundary")
    with np.load(old_root / "value-labels.npz", allow_pickle=False) as previous:
        for e in es:
            i = e["episode_index"]
            if i < 874:
                original = prior["episodes"][i]
                need(dict(original, calibration=False) == e, "shared physical episode changed")
                # No older-model inference here. Bind exact features to the baseline
                # reconstruction already independently sealed by the primary stage.
                x = physical_feature(e)
                with np.load(N / "value-features" / f"{i:04d}.npz", allow_pickle=False) as z:
                    need(str(z["binding"]) == binding(original), "original cache binding differs")
                    np.testing.assert_array_equal(x, z["x"])
                old_value = previous[f"values_{i}"].copy()
            else:
                old_value, counts = infer_older_new(e, models)
                clip_counts[0] += counts[0]
                clip_counts[1] += counts[1]
            result[i], count = fixed_blend(old_value, fresh[i], e)
            clip_counts[2] += count
    return result, dict(shared_prior_values_reused_exactly=874,
                        older_inference_new_episodes=len(es) - 874,
                        older_inference_component_evaluations=2 * (len(es) - 874),
                        component_clip_counts_new_old0_new_old1_all_fresh=clip_counts,
                        all_component_family_nonmembership_checks=3 * len(es))


def contract_document():
    return dict(kind="round03-fixed-prior-ensemble-fresh-value-v1", method=METHOD,
                declared_utc=datetime.now(timezone.utc).isoformat(), corpus_sha256=sha(CORPUS),
                source_sha256={**primary.source_hashes(), **binding_hashes()},
                input_choice_sha256=sha(N / "value-selection.json"),
                original_primary_contract_unchanged=True,
                supersedes_no_automatic_fallback_only_for_this_explicit_method=True,
                primary_failure_sha256=sha(PRIMARY / "fit-receipt.json"),
                prechoice_sha256=sha(PRECHOICE),
                two_stage_weights=[.5, .5], expanded_constituent_weights=[.25, .25, .5],
                projection="each constituent independently to [-1+t/(2H),0], then fixed arithmetic",
                shared874="reuse byte-exact selected R4 ensemble values bound to independently verified baseline cache",
                new_family_scope="only current R4 4035..4039 physical TRAIN parents/children, same family OOF",
                no_optimizer=True, no_adaptive_weight=True, no_policy_screen_used=True,
                same_gate_keys=sorted(CHECKS), unchanged_primary_calibration_and_acceptance=True,
                selection_eligible=False, failure_does_not_authorize_retry=True)


def run(output=OUTPUT):
    corpus, prior, old_root, old_report, raw_report, rejected = check()
    need(not output.exists(), "refuse prior or partial fallback attempt")
    output.mkdir(parents=True)
    contract = contract_document()
    write(output / CONTRACT, contract)  # Before opening any new blended predictions.
    fresh = read_primary(corpus["episodes"])
    with np.load(old_root / "value-labels.npz", allow_pickle=False) as old:
        again, _, _ = summarize(corpus, fresh, raw_report, old, old_report)
    need(all(rejected[k] == v for k, v in again.items()), "primary scientific rejection not numerically reproduced")
    mixed, membership = blend_predictions(corpus, prior, old_root, old_report, fresh)
    with np.load(old_root / "value-labels.npz", allow_pickle=False) as old:
        receipt, arrays, report = summarize(corpus, mixed, raw_report, old, old_report)

    # Fresh independent checkpoint loads: no first-pass prediction arrays are reused.
    reconstructed = primary.independent_predictions(PRIMARY, CACHE, corpus["episodes"], raw_report)
    for i in fresh:
        np.testing.assert_array_equal(fresh[i], reconstructed[i])
    mixed_again, membership_again = blend_predictions(corpus, prior, old_root, old_report, reconstructed)
    need(membership == membership_again, "independent component audit differs")
    for i in mixed:
        np.testing.assert_array_equal(mixed[i], mixed_again[i])
    with np.load(old_root / "value-labels.npz", allow_pickle=False) as old:
        receipt_again, arrays_again, _ = summarize(corpus, mixed_again, raw_report, old, old_report)
    need(receipt == receipt_again, "independent fixed-weight gates differ")
    for key in arrays:
        np.testing.assert_array_equal(arrays[key], arrays_again[key])
    primary.verify_scalar_labels(corpus["episodes"], arrays, report["thresholds"])
    need(contract["source_sha256"] == {**primary.source_hashes(), **binding_hashes()}
         and contract["corpus_sha256"] == sha(CORPUS), "fixed blend inputs changed during verification")
    receipt.update(method=METHOD, manifest_sha256=sha(CORPUS), no_adaptive_weight=True,
                   no_policy_screen_used=True, primary_scientific_rejection_sha256=sha(PRIMARY / "fit-receipt.json"),
                   value_contract_sha256=sha(output / CONTRACT), weights=[.25, .25, .5],
                   component_verification=membership)
    write(output / "fit-receipt.json", receipt)
    proof = dict(verified_episodes=len(corpus["episodes"]), exact_gates=True,
                 exact_projected_predictions=True, exact_reconstructed_labels=True,
                 max_checkpoint_prediction_error=0., selection_eligible=False,
                 eligible_for_round3_training=may_publish(receipt),
                 family_nonmembership_checks=3 * len(corpus["episodes"]),
                 fit_receipt_sha256=sha(output / "fit-receipt.json"),
                 value_contract_sha256=sha(output / CONTRACT), method=METHOD,
                 no_adaptive_weight=True, no_policy_screen_used=True)
    if may_publish(receipt):
        np.savez_compressed(output / "value-labels.npz", **arrays)
        report.update(viable=True, production_scope=True, eligible_for_round3_training=True,
                      selection_eligible=False, manifest_sha256=sha(CORPUS),
                      labels_sha256=sha(output / "value-labels.npz"),
                      fit_receipt_sha256=sha(output / "fit-receipt.json"),
                      projection_gates=receipt["checks"], method=METHOD, no_adaptive_weight=True,
                      no_policy_screen_used=True, ensemble_weights=[.25, .25, .5],
                      value_contract_sha256=sha(output / CONTRACT),
                      adaptation="fixed equal mixture of prior selected projected ensemble and fresh projected OOF critic")
        primary.report_support(report, corpus["episodes"], arrays)
        write(output / "value-report.json", report)
        proof.update(value_report_sha256=sha(output / "value-report.json"),
                     labels_sha256=sha(output / "value-labels.npz"))
    write(output / "verification.json", proof)
    return receipt


def select(output=OUTPUT):
    corpus, _, _, _, _, _ = check()
    contract, receipt, proof = [load(output / name) for name in (CONTRACT, "fit-receipt.json", "verification.json")]
    need(may_publish(receipt), "fixed fallback rejected: no actor labels authorized")
    report = load(output / "value-report.json")
    need(contract["source_sha256"] == {**primary.source_hashes(), **binding_hashes()}
         and contract["corpus_sha256"] == receipt["manifest_sha256"] == report["manifest_sha256"] == sha(CORPUS)
         and contract["two_stage_weights"] == [.5, .5]
         and contract["expanded_constituent_weights"] == receipt["weights"] == report["ensemble_weights"] == [.25, .25, .5]
         and receipt["method"] == proof["method"] == report["method"] == METHOD
         and receipt["no_adaptive_weight"] is report["no_adaptive_weight"] is proof["no_adaptive_weight"] is True
         and receipt["no_policy_screen_used"] is report["no_policy_screen_used"] is proof["no_policy_screen_used"] is True
         and receipt["primary_scientific_rejection_sha256"] == sha(PRIMARY / "fit-receipt.json")
         and proof["value_contract_sha256"] == receipt["value_contract_sha256"] == sha(output / CONTRACT)
         and proof["fit_receipt_sha256"] == report["fit_receipt_sha256"] == sha(output / "fit-receipt.json")
         and proof["value_report_sha256"] == sha(output / "value-report.json")
         and proof["labels_sha256"] == report["labels_sha256"] == sha(output / "value-labels.npz")
         and proof["verified_episodes"] == len(corpus["episodes"])
         and proof["family_nonmembership_checks"] == 3 * len(corpus["episodes"])
         and proof["exact_gates"] is proof["exact_projected_predictions"] is proof["exact_reconstructed_labels"] is True
         and proof["eligible_for_round3_training"] is report["eligible_for_round3_training"] is True,
         "unverified or changed fixed-ensemble selection")
    selected = {key: dict(path=str(output / name), sha256=sha(output / name)) for key, name in
                (("report", "value-report.json"), ("labels", "value-labels.npz"),
                 ("fit_receipt", "fit-receipt.json"), ("verification", "verification.json"))}
    doc = dict(kind="round03-verified-train-value-choice-v1", method=METHOD,
               output_dir=str(output), corpus_sha256=sha(CORPUS), selected_files=selected,
               no_policy_screen_used=True, no_adaptive_weight=True,
               primary_rejection_fit_receipt_sha256=sha(PRIMARY / "fit-receipt.json"),
               value_contract_sha256=sha(output / CONTRACT), weights=[.25, .25, .5])
    path = output / "selection.json"
    if path.exists():
        need(load(path) == doc, "sealed selection differs")
    else:
        write(path, doc)
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("check", "run", "select"))
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.operation == "check":
        check()
        print("READY_FIXED_BLEND: no predictions, declaration, or output writes")
    elif args.operation == "run":
        need(args.execute, "run requires explicit --execute")
        result = run()
        print("ROUND03_FIXED_VALUE", result)
        if not result["passed"]:
            sys.exit(10)
    else:
        need(args.execute, "selection requires explicit --execute")
        print(select())


if __name__ == "__main__":
    main()
