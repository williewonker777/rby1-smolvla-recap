"""CPU diagnostic: actor-label variants from the Round04p critic values, for code/label_action_effect.py.

TASK-390 2026-11-29 (Claude). Each variant uses round-04q-smooth/smooth_labels.label() (R5 4040-4044
60th-percentile thresholds, zero snap and zero floor) with a different advantage horizon N and value
smoothing window, then the same forcing (oracle and verified corrections True). Two controls:
  shifted : the Round04q labels, each autonomous episode's label sequence circularly shifted by a random
            offset (keeps share and run lengths, breaks the alignment with states and actions)
  outcome : autonomous frames labelled by their episode's success (not an advantage)
Writes OUTDIR/<name>.npz with labels_<episode_index>. Never trains or evaluates a policy.
Usage: label_variants.py OUTDIR [NAME ...]   (names: only those variants, no controls)
"""
import json
import sys
from pathlib import Path

import numpy as np

import smooth_labels as S  # round-04q-smooth/

VARIANTS = {"n50_w25": (50, 25), "n50_w1": (50, 1), "n15_w25": (15, 25), "n15_w1": (15, 1),
            "n25_w25": (25, 25), "n100_w25": (100, 25),
            "mc_w25": (2000, 25), "mc_w1": (2000, 1)}  # N >= every episode: Monte Carlo advantage G_t - V(o_t)


def main(outdir, names=()):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=False)
    es = json.loads(S.CORPUS.read_text())["episodes"]
    with np.load(S.SOURCE_LABELS, allow_pickle=False) as z:
        source = {k: np.array(z[k]) for k in z.files}
    summary = {}
    made = {}
    for name, (n, w) in VARIANTS.items():
        if names and name not in names:
            continue
        S.N_STEP = n
        flags, _, thresholds, _, _ = S.label(es, source, window=w)
        lab = {e["episode_index"]: S.force(e, flags[e["episode_index"]]) for e in es}
        made[name] = lab
        auto = np.concatenate([lab[e["episode_index"]][e["actor_start"]:] for e in es if e["source"] == "autonomous"])
        summary[name] = dict(n_step=n, window=w, autonomous_positive_share=float(auto.mean()), thresholds=thresholds)
    S.N_STEP = 50
    if names:
        for name, lab in made.items():
            np.savez(outdir / f"{name}.npz", **{f"labels_{i}": v for i, v in lab.items()})
        (outdir / "variants.json").write_text(json.dumps(summary, indent=2) + "\n")
        print("LABEL_VARIANTS", json.dumps({k: v.get("autonomous_positive_share") for k, v in summary.items()}))
        return
    rng = np.random.default_rng(1000)
    base = made["n50_w25"]
    shifted, outcome = {}, {}
    for e in es:
        i = e["episode_index"]
        if e["source"] == "autonomous":
            shifted[i] = np.roll(base[i], int(rng.integers(len(base[i]))))
            outcome[i] = np.full(len(base[i]), bool(e["success"]))
        else:
            shifted[i] = outcome[i] = base[i]
    made["shifted"], made["outcome"] = shifted, outcome
    summary["shifted"] = dict(control="Round04q labels circularly shifted per autonomous episode (seed 1000)")
    summary["outcome"] = dict(control="autonomous frames labelled by episode success")
    for name, lab in made.items():
        np.savez(outdir / f"{name}.npz", **{f"labels_{i}": v for i, v in lab.items()})
    (outdir / "variants.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("LABEL_VARIANTS", json.dumps({k: v.get("autonomous_positive_share") for k, v in summary.items()}))


if __name__ == "__main__":
    main(sys.argv[1], tuple(sys.argv[2:]))
