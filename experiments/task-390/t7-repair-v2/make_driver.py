"""T7 recipe v2 driver (TASK-390, Claude, 2026-12-02): render repair_v2.py from round-11-iter/repair_iter.py (sha pinned).

Only the collector changes: the T7 v2 collector (repair_t7_v2.py, sha pinned) is loaded instead of the frozen component
collector, so the frozen v1 trigger and plan still come first and the v2 trigger is added after it. Parent policies: the
Round09 VLM T7 specialist (the Round11 T7 behavior policy). Task list: T7 only. Replay checks, output layout and the
no-takeover rule are those of repair_iter.py.
Usage: make_driver.py [--check]
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
SRC = E / "round-11-iter/repair_iter.py"
SRC_SHA = "0e1f9858d77a5b8e36bcfbe4c849fe4e300d820e3fead8dced78af63b0830211"
COLLECTOR_SHA = "ba4f2104c12adb396935daf3c30064d3e70b9c7fb6b9ef5c88b7a6173aac4cc7"
OUT = HERE / "repair_v2.py"
EDITS = [
    ('"""Round11-iter copy of round-06-repeat/repair_repeats.py',
     '"""T7 recipe v2 driver (t7-repair-v2/make_driver.py): round-11-iter/repair_iter.py with the T7 v2 collector\n'
     '(t7-repair-v2/repair_t7_v2.py) in place of the frozen component collector. Source text: Round11-iter copy of round-06-repeat/repair_repeats.py'),
    ("PARENT_POLICY_SHA = {'T7': 'afa31f6aadc33f1ade48699a64437efdc6ad34138698231d58bcf2dab42f4d94', 'T10': '37937c54633281f1e7cf0c3d1ecd278efa85f308cac41e26731e5e249611d95b'}  # Round11-iter: the Round09 VLM specialist per task\n",
     "PARENT_POLICY_SHA = {'T7': 'afa31f6aadc33f1ade48699a64437efdc6ad34138698231d58bcf2dab42f4d94'}  # the Round09 VLM T7 specialist\n"
     f'COLLECTOR = Path(__file__).resolve().parent / "repair_t7_v2.py"\nCOLLECTOR_SHA = "{COLLECTOR_SHA}"\n'),
    ('TASKS = ("T7", "T10")  # Round11-iter\n', 'TASKS = ("T7",)  # T7 recipe v2\n'),
    ('    mods = baseline.collected_plugin(a.task)  # fresh module objects of the frozen collectors\n',
     '    import hashlib\n'
     '    need(hashlib.sha256(COLLECTOR.read_bytes()).hexdigest() == COLLECTOR_SHA, "T7 v2 collector changed")\n'
     '    mods = [baseline.plugin(COLLECTOR)]  # T7 recipe v2: one collector (v1 trigger first, then v2)\n'),
    ('    sys.argv = [str(baseline.COLLECTORS[baseline.RECIPE[a.task][0]]), "--parent", str(parent), "--output", str(a.output)]\n',
     '    sys.argv = [str(COLLECTOR), "--parent", str(parent), "--output", str(a.output)]\n'),
]


def render():
    text = SRC.read_text()
    if hashlib.sha256(text.encode()).hexdigest() != SRC_SHA:
        raise SystemExit("Round11 correction driver changed")
    for old, new in EDITS:
        if text.count(old) != 1:
            raise SystemExit(f"expected one occurrence of {old[:60]!r}, found {text.count(old)}")
        text = text.replace(old, new)
    return text


if __name__ == "__main__":
    t = render()
    if sys.argv[1:] == ["--check"]:
        if OUT.read_text() != t:
            raise SystemExit("repair_v2.py differs from its regeneration")
    else:
        if OUT.exists():
            raise SystemExit("already written")
        OUT.write_text(t)
    print("repair_v2.py", hashlib.sha256(t.encode()).hexdigest())
