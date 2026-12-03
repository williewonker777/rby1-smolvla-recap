"""Actual RECAP indicator support on previously successful TRAIN behavior."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

O = Path(__file__).resolve().parent
N = O.parents[1]
E = N.parent
sys.path.insert(0, str(E/"followup/code"))
from diagnose_actor_corrections import load, sha, save_once, IDENTITIES


def pair(ep):
    return ep["dataset_root"], ep["physical_episode_index"]


def eligible(e):
    return e["source"] == "autonomous" and e["success"] is True


def labels(arr, e):
    v = arr[f"labels_{e['episode_index']}"]
    if v.shape != (e["preterminal_actions"],) or not np.isin(v, (0, 1)).all():
        raise ValueError("different physical indicator coverage")
    return np.asarray(v, bool)


def frame_stats(y):
    return dict(view_frames=len(y), positive=int(np.sum(y)), fraction=float(y.mean()))


def audit():
    current = N/"corpus.json"
    past = E/"round-01/corpus.json"
    rc = load(current)
    r4 = rc["episodes"]
    r3 = {pair(e): e for e in load(past)["episodes"]}
    d1 = [e for e in r4 if eligible(e) and 4000 <= e["seed"] <= 4019 and e.get("policy_sha256") == IDENTITIES["B0"]]
    d2 = [e for e in r4 if eligible(e) and e["calibration"] and 4030 <= e["seed"] <= 4034]
    if len(d2) != 21 or len({e["task"] for e in d1}) != 10:
        raise ValueError("wrong successful training scope")
    a1 = E/"round-01/value/value-labels.npz"
    a2 = N/"value-ensemble/value-labels.npz"
    agg = {}
    with np.load(a1, allow_pickle=False) as z, np.load(a2, allow_pickle=False) as x:
        for t in (f"T{n}" for n in range(1,11)):
            arc = [e for e in d1 if e["task"] == t]
            latest = [e for e in d2 if e["task"] == t]
            before, after, before_q, after_q = [], [], [], []
            for e in arc:
                p = r3[pair(e)]
                if any(p[k] != e[k] for k in ("family", "numeric_sha256", "preterminal_actions", "success")):
                    raise ValueError("different nominal trajectory received compared indicators")
                f, g = labels(z,p), labels(x,e)
                before.append(f)
                after.append(g)
                before_q.append(f[::50])
                after_q.append(g[::50])
            aa, bb = np.concatenate(before), np.concatenate(after)
            aq, bq = np.concatenate(before_q), np.concatenate(after_q)
            agg[t] = dict(B0_actual_success_episodes=len(arc), R3_nominal_all=frame_stats(aa), R4_nominal_all=frame_stats(bb),
                          R3_nominal_stock_queries=frame_stats(aq), R4_nominal_stock_queries=frame_stats(bq),
                          earlier_positive_now_negative=int(np.sum(aq & ~bq)), new_positive=int(np.sum(~aq & bq)),
                          latest_R3_actual_success_episodes=len(latest))
            if latest:
                q = np.concatenate([labels(x,e)[::50] for e in latest])
                agg[t]["R4_latest_R3_stock_queries"] = frame_stats(q)
    simple = {k:float(np.mean([v[k]["fraction"] for v in agg.values()])) for k in
              ("R3_nominal_all", "R4_nominal_all", "R3_nominal_stock_queries", "R4_nominal_stock_queries")}
    return dict(kind="successful-only-original-TRAIN-indicator-audit-v1", total_original_B0_successes=len(d1),
                total_latest_R3_successes=len(d2), by_task=agg, task_macro_fractions=simple,
                input_hashes={str(p):sha(p) for p in (current,past,a1,a2)},
                no_label_write=True, official_results_used=False,
                caution="A RECAP indicator is a relative advantage estimate, not the original success bit. "
                        "Lower positive support on real successes cannot prove lower policy success or justify blanket relabeling.")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    r=audit()
    if p.parse_args().write:
        save_once(O/"actual-label-support.json",r)
    else:
        print(json.dumps(r, indent=2))
