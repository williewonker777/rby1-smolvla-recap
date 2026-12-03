"""Round07 in-distribution CFG report: beta=2 specialist vs beta=1 specialist vs B0, paired by (scene, noise seed).

TASK-390 2026-11-30 (Claude). Diagnostic only; same TRAIN scenes 4040-4049 x repeats 0,1 as report.py.
"""
import json
from math import comb
from pathlib import Path

C = Path(__file__).resolve().parent
E = C.parent
SEEDS = range(4040, 4050)


def ok(root, r, task, seed):
    m = root / f"r{r}/train/{task}/seed-{seed}/manifest.json"
    return bool(json.loads(m.read_text())["success_original"]) if m.is_file() else None


def sign_p(a, b):
    n, k = a + b, min(a, b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


out = {}
for task in ("T3", "T10", "T7"):
    keys = [(s, r) for s in SEEDS for r in (0, 1)]
    cfg = {k: ok(C / "cfg2/autonomous", k[1], task, k[0]) for k in keys}
    if any(v is None for v in cfg.values()):
        continue
    one = {k: ok(C / "autonomous", k[1], task, k[0]) for k in keys}
    b0 = {k: ok(E / "round-06-repeat/autonomous", k[1], task, k[0]) for k in keys}
    out[task] = dict(cfg2=sum(cfg.values()), beta1=sum(bool(x) for x in one.values()), b0_same_noise=sum(b0.values()), n=len(keys),
                     cfg2_vs_b0=[sum(cfg[k] and not b0[k] for k in keys), sum(b0[k] and not cfg[k] for k in keys)],
                     cfg2_vs_b0_sign_p=round(sign_p(sum(cfg[k] and not b0[k] for k in keys), sum(b0[k] and not cfg[k] for k in keys)), 4),
                     per_scene={s: [int(cfg[(s, 0)]), int(cfg[(s, 1)])] for s in SEEDS})
(C / "report-cfg2.json").write_text(json.dumps(out, indent=1))
print("CFG2_REPORT", json.dumps({k: {x: v[x] for x in v if x != "per_scene"} for k, v in out.items()}))
