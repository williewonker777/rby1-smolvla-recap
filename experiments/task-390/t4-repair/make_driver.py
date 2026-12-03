"""T4 recipe v2 driver (TASK-390, Claude, delegated, 2026-12-02): render repair_t4.py from round-12-iter/repair_iter.py
(sha pinned).

Only the task, the parent policy and the collector change. The parent must be a completed, failed (horizon) TRAIN
rollout of B0 (the T4 behavior policy) from round-06-repeat/collect_repeats.py. The collector is
t4-repair/repair_t4_collector.py (sha pinned), the only T4 collector. Replay checks, output layout and the no-takeover
rule are those of repair_iter.py.
Usage: make_driver.py [--check]
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
SRC = E / "round-12-iter/repair_iter.py"
SRC_SHA = "eade3a404e3bf9377590d41886b86bccc3c329e2c331ac42bb6de771e40149f4"
COLLECTOR_SHA = "4e5a24ef93f65facc81aa55cbbc66512c1ca253fbb4f04c10adec18d07436634"
B0_SHA = "ed7c71790804083b256a053ba0155299effb76a3e8b7c502df9384a5fccbea33"
OUT = HERE / "repair_t4.py"
EDITS = [
    ('"""Round12-iter copy of round-06-repeat/repair_repeats.py',
     '"""T4 recipe v2 driver (t4-repair/make_driver.py): round-12-iter/repair_iter.py for T4 only, B0 parents, the T4 v2\n'
     'collector (t4-repair/repair_t4_collector.py). Source text: Round12-iter copy of round-06-repeat/repair_repeats.py'),
    ("PARENT_POLICY_SHA = {'T3': '1d4e417532fcb9b16fc3a8235066628a9e5a9eda4f0882362ce72594e8833ce6', 'T9': 'ed7c71790804083b256a053ba0155299effb76a3e8b7c502df9384a5fccbea33'}  # Round12-iter: the behavior policy per task\n",
     f"PARENT_POLICY_SHA = {{'T4': '{B0_SHA}'}}  # T4 recipe v2: B0\n"
     f'COLLECTOR = Path(__file__).resolve().parent / "repair_t4_collector.py"\nCOLLECTOR_SHA = "{COLLECTOR_SHA}"\n'),
    ('TASKS = ("T3", "T9")  # Round12-iter\n', 'TASKS = ("T4",)  # T4 recipe v2\n'),
    ('    mods = baseline.collected_plugin(a.task)  # fresh module objects of the frozen collectors\n',
     '    import hashlib\n'
     '    need(hashlib.sha256(COLLECTOR.read_bytes()).hexdigest() == COLLECTOR_SHA, "T4 v2 collector changed")\n'
     '    mods = [baseline.plugin(COLLECTOR)]  # T4 recipe v2: one collector\n'),
    ('    sys.argv = [str(baseline.COLLECTORS[baseline.RECIPE[a.task][0]]), "--parent", str(parent), "--output", str(a.output)]\n',
     '    sys.argv = [str(COLLECTOR), "--parent", str(parent), "--output", str(a.output)]\n'),
]


def render():
    text = SRC.read_text()
    if hashlib.sha256(text.encode()).hexdigest() != SRC_SHA:
        raise SystemExit("Round12 correction driver changed")
    for old, new in EDITS:
        if text.count(old) != 1:
            raise SystemExit(f"expected one occurrence of {old[:60]!r}, found {text.count(old)}")
        text = text.replace(old, new)
    return text


if __name__ == "__main__":
    t = render()
    if sys.argv[1:] == ["--check"]:
        if OUT.read_text() != t:
            raise SystemExit("repair_t4.py differs from its regeneration")
    else:
        if OUT.exists():
            raise SystemExit("already written")
        OUT.write_text(t)
    print("repair_t4.py", hashlib.sha256(t.encode()).hexdigest())
