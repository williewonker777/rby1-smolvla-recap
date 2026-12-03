"""CPU check of value_fit.fit on a small synthetic corpus (temp dir only).

Checks: report/labels are written; thresholds equal the plain 60th percentile of the
calibrators' advantages (no floor), ~40% calibrator frames positive per task; verified
teacher suffixes and oracle frames are all positive (2026-11-29 16:37); label arrays cover every
actor frame; the autonomous outcome-separation gate matches its reported shares.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import value_fit as F  # noqa: E402


def corpus(rng):
    es = []

    def add(**k):
        k.update(episode_index=len(es), family=f"{k['task']}:{k['seed']}", dataset_root=f"/synthetic/{len(es)}",
                 physical_episode_index=0, row_start=0)
        es.append(k)

    for t in range(1, 11):
        task, h = f"T{t}", 80
        for s in range(4):
            add(task=task, seed=s, source="oracle", success=True, preterminal_actions=int(rng.integers(50, 79)),
                horizon=h, actor_start=0, calibration=False)
        for s in list(range(4040, 4045)) + [4030, 4031]:
            ok = bool(s % 2)
            add(task=task, seed=s, source="autonomous", success=ok,
                preterminal_actions=int(rng.integers(50, 79)) if ok else h, horizon=h, actor_start=0,
                calibration=4040 <= s <= 4044)
        add(task=task, seed=4030, source="scripted_recovery", success=True, correction_verified=True,
            preterminal_actions=int(rng.integers(60, 79)), horizon=h, actor_start=20, calibration=False)
    return dict(episodes=es)


def main():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        c = corpus(rng)
        (tmp / "corpus.json").write_text(json.dumps(c))
        cache = tmp / "cache"; cache.mkdir()
        for e in c["episodes"]:
            n = e["preterminal_actions"] + 1
            img = rng.normal(size=(n, 2880)).astype(np.float16)
            img[:, 0] += 2.0 * e["success"]  # a learnable outcome signal
            np.savez(F.feature_path(cache, e), img=img,
                     state=rng.normal(size=(n, 16)).astype(np.float32), binding=F.binding(e))
        rc = F.fit(updates=40, cache=cache, out=tmp / "out", corpus_path=tmp / "corpus.json",
                   check_sha=False, old_labels=None)
        report = json.loads((tmp / "out/value-report.json").read_text())
        print("rc", rc, "checks", report["checks"])
        cal = report["calibration"]
        for task, row in cal.items():
            share = row["positive"] / row["frames"]
            assert .35 <= share <= .41, (task, share)
            assert row["epsilon"] == report["thresholds"][task]
        assert any(row["epsilon"] < 1e-7 for row in cal.values()), "expected some negative thresholds (no floor)"
        if report["viable"]:
            labels = np.load(tmp / "out/value-labels.npz")
            for e in c["episodes"]:
                flags = labels[f"labels_{e['episode_index']}"]
                assert flags.shape == (e["preterminal_actions"],)
                if e["source"] == "scripted_recovery":
                    assert flags[e["actor_start"]:].all()
                if e["source"] == "oracle":
                    assert flags.all(), "oracle frames must be forced positive"
        sep = report["autonomous_outcome"]
        assert abs(sep["separation"] - (sep["success_positive_share"] - sep["failure_positive_share"])) < 1e-12
        assert report["checks"]["autonomous_outcome_separation"] == (sep["separation"] >= .10)
        assert "t1_normal_grasp_support" not in report["checks"] and report["oracle_forced_positive"] is True
        print("outcome separation", round(sep["separation"], 3))
        print("VALUE_FIT_TEST_OK viable=", report["viable"], "neg_eps_tasks=",
              sum(row["epsilon"] < 0 for row in cal.values()))


if __name__ == "__main__":
    main()
