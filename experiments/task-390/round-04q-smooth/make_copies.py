"""One-off: write the Round04q copies of the Round04p actor and evaluation scripts (run once, before 04q).

Each copy is the Round04p file with only the replacements listed here (every old text must occur exactly
once). The Round04p sources are pinned by sha256 so a later edit there cannot leak in. Changes: labels =
round-04q-smooth/labels (smooth_labels.py), the init stays round-04p-paper/init (smolvla_base weights, B0
config), candidate paths and record names round04q, and the confirmation criterion is the loop goal
(superiority over B0: point >= +5 pp and lower95 > 0; R1 reported). Recipe, corpus, sampling, evaluator
command, seeds and reused R1/B0 groups are unchanged.
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "round-04p-paper"
PINNED = {
    "actor_from_base.py": "8144c2b5d51e702dd691dc34658785226c933ed7bf46bcfe4b30ce1348500618",
    "arms.py": "145b693c5d198b8f331c773ac6b66cf130a1a0f3db25c5df74bbe0b079738cf0",
    "report.py": "fef6a5bbefbcd7d28673bbd7b1eeed27f2a89dc24e0b58f1ee046e9235e54971",
    "eval.bash": "2f0e0af2f7771e3f7dc169ba64bf935f6d553bb33e4c67690a395b33e9f60429",
}
EDITS = {
    "actor_from_base.py": [
        ('"""Round04p actor: RECAP from the pre-trained checkpoint on all data (paper items 5 and 7).',
         '"""Round04q actor (copy of round-04p-paper/actor_from_base.py; only the labels and record names change).\n\n'
         'Labels: round-04q-smooth/labels from smooth_labels.py (Round04p critic values averaged over 25 frames,\n'
         'exact zero advantages, zero floor). Same init (round-04p-paper/init: smolvla_base weights with B0\n'
         'config/normalizer), corpus C978 and 60,000-step recipe.\n'
         'Round04p text: RECAP from the pre-trained checkpoint on all data (paper items 5 and 7).'),
        ('INIT = HERE / "init/pretrained_model"', 'INIT = E / "round-04p-paper/init/pretrained_model"'),
        ('"require passing hash-bound Round04p critic labels"', '"require passing hash-bound Round04q labels"'),
        ('kind="round04p-from-base-recap-actor-v1", stage="round04p"', 'kind="round04q-from-base-recap-actor-v1", stage="round04q"'),
        ('print("ROUND04P_ACTOR_PASS"', 'print("ROUND04Q_ACTOR_PASS"'),
        ('default=HERE / "value/value-labels.npz"', 'default=HERE / "labels/value-labels.npz"'),
        ('default=HERE / "value/value-report.json"', 'default=HERE / "labels/value-report.json"'),
    ],
    "arms.py": [
        ('"""Round04p evaluation populations, shared by eval.bash, report.py and round-05p-acquisition/acquire.py.',
         '"""Round04q evaluation populations (copy of round-04p-paper/arms.py; only the candidate names change).\n\n'
         'Round04p text: evaluation populations, shared by eval.bash, report.py and round-05p-acquisition/acquire.py.'),
        ('"eval-round4p-development-candidate"', '"eval-round4q-development-candidate"'),
        ('"eval-round4p-confirmation-candidate"', '"eval-round4q-confirmation-candidate"'),
    ],
    "report.py": [
        ('"""Round04p policy-only results from the stock evaluator\'s per-episode files.',
         '"""Round04q policy-only results (copy of round-04p-paper/report.py; the confirmation criterion is the\n'
         'loop goal: superiority over B0, point >= +5 pp and lower95 > 0; the R1 comparison is reported).\n\n'
         'Round04p text: policy-only results from the stock evaluator\'s per-episode files.'),
        ('kind=f"round04p-{phase}-report-v1"', 'kind=f"round04q-{phase}-report-v1"'),
        ('out["criterion"] = "vs R1 point >= 5 and lower95 > 0; vs B0 point >= 0 and lower95 > -5"\n'
         '        out["criterion_passed"] = bool(vr[0] >= 4.999999 and vr[1] > 0 and vb[0] >= 0 and vb[1] > -5)',
         'out["criterion"] = "vs B0 point >= 5 and lower95 > 0 (superiority, the loop goal); vs R1 reported"\n'
         '        out["criterion_passed"] = bool(vb[0] >= 4.999999 and vb[1] > 0)'),
    ],
    "eval.bash": [
        ('# Round04p unassisted policy evaluation with the stock evaluator',
         '# Round04q (copy of round-04p-paper/eval.bash; candidate names change) unassisted policy evaluation with the stock evaluator'),
        ('label="eval-round4p-$phase-candidate-$task"', 'label="eval-round4q-$phase-candidate-$task"'),
    ],
}


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def render(name):
    text = (SRC / name).read_text()
    if sha(text) != PINNED[name]:
        raise SystemExit(f"{name}: Round04p source changed")
    for old, new in EDITS[name]:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: expected one occurrence of {old[:60]!r}")
        text = text.replace(old, new)
    return text


def main(check=False):
    for name in PINNED:
        text = render(name)
        out = HERE / name
        if check:
            if out.read_text() != text:
                raise SystemExit(f"{name}: copy differs from its regeneration")
        else:
            if out.exists():
                raise SystemExit(f"{name}: already written")
            out.write_text(text)
            if name.endswith(".bash"):
                out.chmod(0o755)
        print(name, sha(text))


if __name__ == "__main__":
    main(check=sys.argv[1:] == ["--check"])
