"""Round13-iter correction scripts (run once). TASK-390 2026-12-02 (Claude, delegated; pi*0.6 Algorithm 1).

T7 k=3 and T10 k=4: the Round11 specialists (round-11-iter/actor-ready-T7, -T10) collect on TRAIN scenes 4000-4039 and their
failures get scripted corrections.
  repair_iter.py (T10): round-06-repeat/repair_repeats.py with only the accepted parent policy (the Round11 T10 specialist)
      and the task list changed, exactly as round-11-iter/make_repair.py; the frozen T10 fixture recipe.
  repair_t7.py (T7): t7-repair-v2/repair_v2.py (the frozen component collector plus the v2 trigger and plan, tested
      2026-12-02 05:08-05:59, 3 of 4 verified) with the accepted parents widened to the Round09 VLM T7 specialist (the
      Round11 rollouts' policy, for the late corrections of the Round11 failures) and the Round11 T7 specialist.
Usage: make_repair.py [--check]
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
R9_T7 = "afa31f6aadc33f1ade48699a64437efdc6ad34138698231d58bcf2dab42f4d94"
R11_T7 = "8e2113810d39a9badc54acc63e2bb181a8b5279a1b5a3d4e98aedc1e74a98c8b"
R11_T10 = "f3a4d17681e58af24d7d2720bf546e4bd3bbba9c59b6dc80d09509a7606e1647"
SOURCES = {
    "repair_iter.py": (E / "round-06-repeat/repair_repeats.py", "077b88c7e0753c8d9c00e1acb04515634f4c3754e60676ee9a7cffd0a35a52a0", [
        ('"""Round06 scripted correction of one failed repeated B0 TRAIN rollout',
         '"""Round13-iter copy of round-06-repeat/repair_repeats.py (round-13-iter/make_repair.py lists every change): the parent\n'
         'is a failed TRAIN rollout of the Round11 T10 specialist.\nSource text: Round06 scripted correction of one failed repeated B0 TRAIN rollout'),
        ('B0_POLICY_SHA = "ed7c71790804083b256a053ba0155299effb76a3e8b7c502df9384a5fccbea33"\n',
         f'PARENT_POLICY_SHA = {{"T10": "{R11_T10}"}}  # Round13-iter: the Round11 T10 specialist\n'),
        ('TASKS = ("T3", "T7", "T10")\n', 'TASKS = ("T10",)  # Round13-iter\n'),
        ('m["policy"]["sha256"] == B0_POLICY_SHA', 'm["policy"]["sha256"] == PARENT_POLICY_SHA.get(task)'),
        ('"require a completed failed repeated B0 TRAIN rollout"', '"require a completed failed Round11-specialist TRAIN rollout"'),
    ]),
    "repair_t7.py": (E / "t7-repair-v2/repair_v2.py", "79734207eecd6eea45a7176d31dcbc6e98de967b2c3ce5149b8c9f890b56ac0f", [
        ('"""T7 recipe v2 driver (t7-repair-v2/make_driver.py):',
         '"""Round13-iter copy of t7-repair-v2/repair_v2.py (round-13-iter/make_repair.py): parents of the Round09 VLM or the Round11\n'
         'T7 specialist. Source text: T7 recipe v2 driver (t7-repair-v2/make_driver.py):'),
        ("PARENT_POLICY_SHA = {'T7': 'afa31f6aadc33f1ade48699a64437efdc6ad34138698231d58bcf2dab42f4d94'}  # the Round09 VLM T7 specialist\n",
         f"PARENT_POLICY_SHA = {{'T7': ('{R9_T7}', '{R11_T7}')}}  # Round13-iter: Round09 VLM or Round11 T7 specialist\n"),
        ('m["policy"]["sha256"] == PARENT_POLICY_SHA.get(task)', 'm["policy"]["sha256"] in PARENT_POLICY_SHA.get(task, ())'),
        ('COLLECTOR = Path(__file__).resolve().parent / "repair_t7_v2.py"\n',
         'COLLECTOR = Path(__file__).resolve().parents[1] / "t7-repair-v2/repair_t7_v2.py"  # Round13-iter: the tested v2 collector\n'),
    ]),
}


def render(name):
    src, digest, edits = SOURCES[name]
    text = src.read_text()
    if hashlib.sha256(text.encode()).hexdigest() != digest:
        raise SystemExit(f"{name}: source changed")
    for old, new in edits:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: expected one occurrence of {old[:60]!r}, found {text.count(old)}")
        text = text.replace(old, new)
    return text


if __name__ == "__main__":
    check = sys.argv[1:] == ["--check"]
    for name in SOURCES:
        t, out = render(name), HERE / name
        if check:
            if out.read_text() != t:
                raise SystemExit(f"{name} differs from its regeneration")
        else:
            if out.exists():
                raise SystemExit(f"{name} already written")
            out.write_text(t)
        print(name, hashlib.sha256(t.encode()).hexdigest())
