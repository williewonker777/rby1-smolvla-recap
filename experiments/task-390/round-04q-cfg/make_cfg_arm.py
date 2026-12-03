"""CFG arm of a RECAP round: its candidate deployed with classifier-free guidance (pi*0.6 Sec. IV-B Eq. 2).

TASK-390 2026-11-29 (Claude, delegated design). Same weights as <round>/actor-ready/deploy (symlinked,
sha256 recorded). One processor change: recap_cfg.UnconditionalTokensStep(beta) right after the stock
tokenizer (vla_lab/scripts/recap_cfg.py), so each of the 10 denoising steps uses
v_u + beta * (v_c - v_u). The evaluation files are the round's own copies with only the candidate path,
the record names and the smoke file changed; R1/B0 groups, seeds, the evaluator command, the
development criterion (candidate > R1 and >= B0) and the confirmation criterion (superiority over B0)
stay as they are. Rounds: 04q (round-04q-smooth), 04r (round-04r-mc) and 06 (round-06-repeat).

Usage: make_cfg_arm.py ROUND BETA            writes ../round-<ROUND>-cfg<BETA>/ (deploy/, arms.py, eval.bash, report.py) once
       make_cfg_arm.py ROUND BETA --check    verifies it against its regeneration
The arm directory sits beside the round's directory because the copies resolve the evidence root as their parent.
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
OUT_ROOT = E
ROUNDS = {
    "04q": dict(
        src="round-04q-smooth", name="Round04q", label="round4q",
        pinned={"arms.py": "ec8c0b20fa0477cdb47e6ab300d9f8f62a1936b4fbca0f3b7221951836d47b62",
                "report.py": "432a8e155b7cbeaecf575ec2ba17b2438ecea9b3ced22ce28385a629068a96ed",
                "eval.bash": "148aa0d203cb4ccaca4b2fa8d038e6ee6dbe37557b4c49a7953787dca283e474"},
        heads={"arms.py": '"""Round04q evaluation populations (copy of round-04p-paper/arms.py; only the candidate names change).',
               "report.py": '"""Round04q policy-only results',
               "eval.bash": "# Round04q (copy of round-04p-paper/eval.bash; candidate names change)"}),
    "04r": dict(
        src="round-04r-mc", name="Round04r", label="round4r",
        pinned={"arms.py": "956947f6404ac8aa47c694f740a9d82028575422eae5c337ebb965365f1369a0",
                "report.py": "b86a2934b852b0c998bfe6ec149a11c7fd83280dfd7e21c75bdc3f5adc74529d",
                "eval.bash": "0c48eb5ae1b8f699abe9d88b771241b62230b4360ca9bfb9d55dabae6f1887cb"},
        heads={"arms.py": '"""Round04r evaluation populations (copy of round-04q-smooth/arms.py; only the candidate names change).',
               "report.py": '"""Round04r (copy of round-04q-smooth/report.py).',
               "eval.bash": "# Round04r (copy of round-04q-smooth/eval.bash; candidate names change)."}),
    "06": dict(  # added 2026-11-30 before any Round06 evaluation
        src="round-06-repeat", name="Round06", label="round6", kind="round06",
        pinned={"arms.py": "f04c2e836c528f8827241ffefbd37a6910bae21737db1e2479486057b384946c",
                "report.py": "58dcd703e97a09570d963bcb0a9b4bf13d2cb3f9ce98e4a2b6ebddf37d51b83f",
                "eval.bash": "2fee43d606258577626b43868ad538995d20ed116d846c3e385884ab9b37bc96"},
        heads={"arms.py": '"""Round06 copy of round-04r-mc/arms.py (round-06-repeat/make_copies.py lists every change).',
               "report.py": '"""Round06 copy of round-04r-mc/report.py (round-06-repeat/make_copies.py lists every change).',
               "eval.bash": "# Round06 copy of round-04r-mc/eval.bash (candidate names change)."}),
}
CFG_MODULE_SHA = "f5d4ac2c496638c624d3404cf9ed374b0a93a8cf75720b9b2b3adce2bfa602a6"


def tag(beta):
    return f"{beta:g}".replace(".", "p")


def edits(r, beta):
    t, R, L, h = tag(beta), r["name"], r["label"], r["heads"]
    K = r.get("kind", L.replace("round4", "round04"))
    note = f"{R}-CFG beta={beta:g} (copy of {r['src']}/{{f}}; candidate path, names{{x}} change: same weights, recap_cfg guidance)."
    return {
        "arms.py": [
            (h["arms.py"], '"""' + note.format(f="arms.py", x="") + f"\n\n{R} text: " + h["arms.py"][3:]),
            ('"candidate": V / "actor-ready/deploy/pretrained_model"', '"candidate": V / "deploy/pretrained_model"'),
            (f'"eval-{L}-development-candidate"', f'"eval-{L}-cfg{t}-development-candidate"'),
            (f'"eval-{L}-confirmation-candidate"', f'"eval-{L}-cfg{t}-confirmation-candidate"'),
        ],
        "report.py": [
            (h["report.py"], '"""' + note.format(f="report.py", x="") + f" {R} text: " + h["report.py"][3:]),
            (f'kind=f"{K}-{{phase}}-report-v1"', f'kind=f"{K}-cfg{t}-{{phase}}-report-v1"'),
        ],
        "eval.bash": [
            (h["eval.bash"], "# " + note.format(f="eval.bash", x=", smoke file") + f"\n# {R} text: " + h["eval.bash"][2:]),
            ('cand="$v/actor-ready/deploy/pretrained_model"', 'cand="$v/deploy/pretrained_model"'),
            ('jq -e \'.passed==true\' "$v/actor-ready/cpu-smoke.json" >/dev/null',
             'jq -e \'.passed==true\' "$v/cfg-smoke.json" >/dev/null'),
            (f'label="eval-{L}-$phase-candidate-$task"', f'label="eval-{L}-cfg{t}-$phase-candidate-$task"'),
        ],
    }


def sha_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def sha_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def render(r, name, beta):
    text = (E / r["src"] / name).read_text()
    if sha_text(text) != r["pinned"][name]:
        raise SystemExit(f"{name}: {r['name']} source changed")
    for old, new in edits(r, beta)[name]:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: expected one occurrence of {old[:60]!r}")
        text = text.replace(old, new)
    return text


def preprocessor(ready, beta):
    import recap_cfg  # vla_lab/scripts; loads the tokenizer to validate
    if sha_file(recap_cfg.__file__) != CFG_MODULE_SHA:
        raise SystemExit("recap_cfg.py changed")
    doc = json.loads((ready / "policy_preprocessor.json").read_text())
    return json.dumps(recap_cfg.configure_cfg_json(doc, beta), indent=2) + "\n"


def main(round_key, beta, check, ready=None):
    r = ROUNDS[round_key]
    if not 1 < beta <= 10:
        raise SystemExit("beta must be in (1, 10]")
    ready = Path(ready) if ready else E / r["src"] / "actor-ready/deploy/pretrained_model"
    out = OUT_ROOT / f"round-{round_key}-cfg{tag(beta)}"
    deploy = out / "deploy/pretrained_model"
    files = sorted(f for f in ready.iterdir() if f.name != "policy_preprocessor.json")
    texts = {name: render(r, name, beta) for name in r["pinned"]}
    pre = preprocessor(ready, beta)
    record = dict(kind="recap-cfg-arm-v2", round=round_key, beta=beta, source=str(ready), cfg_module_sha256=CFG_MODULE_SHA,
                  linked={f.name: sha_file(f) for f in files}, preprocessor_sha256=sha_text(pre),
                  copies={name: sha_text(t) for name, t in texts.items()})
    if check:
        for name, t in texts.items():
            if (out / name).read_text() != t:
                raise SystemExit(f"{name}: copy differs from its regeneration")
        if (deploy / "policy_preprocessor.json").read_text() != pre:
            raise SystemExit("preprocessor differs from its regeneration")
        for f in files:
            if (deploy / f.name).resolve(strict=True) != f.resolve(strict=True):
                raise SystemExit(f"{f.name}: link target changed")
        if json.loads((out / "cfg-arm.json").read_text()) != record:
            raise SystemExit("cfg-arm.json differs (weights or files changed)")
        print("CFG_ARM_VERIFIED", out)
        return
    if out.exists():
        raise SystemExit(f"{out}: already written")
    deploy.mkdir(parents=True)
    for f in files:
        (deploy / f.name).symlink_to(f.resolve(strict=True))
    (deploy / "policy_preprocessor.json").write_text(pre)
    for name, t in texts.items():
        (out / name).write_text(t)
        if name.endswith(".bash"):
            (out / name).chmod(0o755)
    (out / "cfg-arm.json").write_text(json.dumps(record, indent=2) + "\n")
    print("CFG_ARM_WRITTEN", out, json.dumps(record["copies"]))


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), sys.argv[3:] == ["--check"])
