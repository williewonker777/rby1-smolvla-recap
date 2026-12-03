"""Round07 in-distribution report: specialist vs B0 on TRAIN scenes 4040-4049 (paired by scene and noise seed).

TASK-390 2026-11-30 (Claude). Diagnostic only. For every target task: specialist successes on (seed, repeat 0/1),
B0's successes on the same (seed, repeat) from round-06-repeat/autonomous, and B0's success rate over all six
Round06 repeats (r0-r5) of the same scenes; plus a paired sign count and an exact two-sided sign-test p-value.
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
for task in ("T3", "T7", "T10"):
    spec = {(s, r): ok(C / "autonomous", r, task, s) for s in SEEDS for r in (0, 1)}
    if any(v is None for v in spec.values()):
        continue
    b0 = {(s, r): ok(E / "round-06-repeat/autonomous", r, task, s) for s in SEEDS for r in range(6)}
    paired_b0 = sum(b0[k] for k in spec)
    up = sum(spec[k] and not b0[k] for k in spec)
    down = sum(b0[k] and not spec[k] for k in spec)
    out[task] = dict(specialist=sum(spec.values()), b0_same_noise=paired_b0, n=len(spec),
                     b0_all_repeats=f"{sum(b0.values())}/{len(b0)}",
                     only_specialist=up, only_b0=down, sign_p=round(sign_p(up, down), 4),
                     per_scene={s: [int(spec[(s, 0)]), int(spec[(s, 1)]), sum(b0[(s, r)] for r in range(6))] for s in SEEDS})
if out:
    up, down = sum(v["only_specialist"] for v in out.values()), sum(v["only_b0"] for v in out.values())
    out["pooled"] = dict(specialist=sum(v["specialist"] for v in out.values() if "n" in v),
                         b0_same_noise=sum(v["b0_same_noise"] for v in out.values() if "n" in v),
                         n=sum(v["n"] for v in out.values() if "n" in v), only_specialist=up, only_b0=down,
                         sign_p=round(sign_p(up, down), 4))
(C / "report.json").write_text(json.dumps(out, indent=1))
print("INDIST_REPORT", json.dumps({k: {x: v[x] for x in v if x != "per_scene"} for k, v in out.items()}))
