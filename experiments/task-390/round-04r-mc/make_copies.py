"""One-off: write the Round04r copies of the Round04q files (run once, before 04r).

Round04r = Round04q with one change: Monte Carlo advantages. The advantage horizon N, 50 steps in
Round04q (and in pi*0.6 at 50 Hz), now spans every episode, so A_t = G_t - V(o_t) with the real
return G_t (the N-step estimator without bootstrapping; recap_value.terminal_advantages already
falls back to the real return when t + N reaches the end). Reason (2026-11-29, diagnostics after the
Round04q stop): in the recorded autonomous data the 50-step labels carry almost no information about
the action once the state is known (nearest-neighbour chunk distance, opposite minus same label,
corrected for state distance: 0.016 action s.d.; a randomly shifted control 0.000), while Monte Carlo
labels carry 0.110, as much as the episode outcome itself (code/label_action_effect.py,
diagnostics/label-variants*/). Critic values, smoothing, zero snap and floor, 60th-percentile rule on
the R5 calibrators, forcing, corpus, init, actor recipe and evaluation are Round04q's.
Gate changes: the reproduction gate now reproduces Round04q's labels exactly with N = 50; the
calibrator class gate becomes "both labels among every task's autonomous actor frames" (the R5
calibrators of T3 and T10 never succeed, so no calibrator frame can be positive there); the
failed-terminal check covers the whole failed episode.
Each copy is the Round04q file with only the replacements below (old text, new text, expected count).
The Round04q sources are pinned by sha256. Usage: make_copies.py [--check]
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
SRC = E / "round-04q-smooth"
PINNED = {
    "smooth_labels.py": "687fe9df40403437b65a05e794240b931e4ce910f720f0e1f60c141221ff96c8",
    "test_smooth_labels.py": "539ba2601fe072cdf0034bc43174e1e2bf8a19bdab4ac64b23eff8f8119c7eea",
    "actor_from_base.py": "fae4e22b67919d5662d96106dcac33e155d286b95c202e2e9552b9616468e60c",
    "arms.py": "ec8c0b20fa0477cdb47e6ab300d9f8f62a1936b4fbca0f3b7221951836d47b62",
    "report.py": "432a8e155b7cbeaecf575ec2ba17b2438ecea9b3ced22ce28385a629068a96ed",
    "eval.bash": "148aa0d203cb4ccaca4b2fa8d038e6ee6dbe37557b4c49a7953787dca283e474",
    "run.bash": "f46c5738abf5b4599a1a9306d99bb64b13317ca5bd072605494d3f11bbf34a76",
    "probe_checkpoint.bash": "2fe557fcb1a98ea75c401dd51eab78939cc9d43be832b1f5e35020d6f35b01aa",
    "../continue-round04q.bash": "fd8c287d3e72e403ce4c7297d4d49181d55ac2b0d57d369f6c1c6528365903ec",
}
TARGET = {"../continue-round04q.bash": E / "continue-round04r.bash"}
EDITS = {
    "smooth_labels.py": [
        ('"""Round04q actor labels: the Round04p critic\'s values, smoothed in time, with exact zero advantages (CPU).',
         '"""Round04r actor labels: Round04q\'s labels with Monte Carlo advantages (N spans every episode) (CPU).\n\n'
         'Copy of round-04q-smooth/smooth_labels.py (round-04r-mc/make_copies.py lists every change and why).\n'
         'Round04q text: Round04q actor labels: the Round04p critic\'s values, smoothed in time, with exact zero advantages (CPU).', 1),
        ('WINDOW, ZERO, PERCENTILE, N_STEP = 25, 1e-9, 60, 50\n',
         'WINDOW, ZERO, PERCENTILE, N_STEP = 25, 1e-9, 60, 100_000  # Round04r: N >= every episode, A_t = G_t - V(o_t)\n'
         'Q_STEP = 50  # Round04q horizon, used only by the reproduction gate\n'
         'Q_LABELS = E / "round-04q-smooth/labels/value-labels.npz"\n'
         'Q_LABELS_SHA = "cbe1d521bb4f1913bebfb3c296a6b62b68592843f31cd5cf1bda792afa13f275"\n', 1),
        ('def label(episodes, source, window=WINDOW, zero=ZERO, floor=True):',
         'def label(episodes, source, window=WINDOW, zero=ZERO, floor=True, n_step=None):', 1),
        ('a = terminal_advantages(values[i], e["preterminal_actions"], e["horizon"], e["success"], N_STEP)',
         'a = terminal_advantages(values[i], e["preterminal_actions"], e["horizon"], e["success"],\n'
         '                                N_STEP if n_step is None else n_step)', 1),
        ('             and sha(SOURCE_REPORT) == SOURCE_REPORT_SHA, "pinned inputs changed")',
         '             and sha(SOURCE_REPORT) == SOURCE_REPORT_SHA and sha(Q_LABELS) == Q_LABELS_SHA, "pinned inputs changed")', 1),
        ('    # Gate 1: the same code with the three changes off gives Round04p\'s labels exactly.\n'
         '    old, *_ = label(es, source, window=1, zero=0, floor=False)\n'
         '    reproduces = all(np.array_equal(force(e, old[e["episode_index"]]), source[f"labels_{e[\'episode_index\']}"]) for e in es)\n',
         '    # Gate 1 (Round04r): the same code with Round04q\'s 50-step horizon gives Round04q\'s labels exactly.\n'
         '    need(N_STEP >= max(e["preterminal_actions"] for e in es), "N must span every episode (Monte Carlo)")\n'
         '    old, *_ = label(es, source, n_step=Q_STEP)\n'
         '    with np.load(Q_LABELS, allow_pickle=False) as q:\n'
         '        reproduces = all(np.array_equal(force(e, old[e["episode_index"]]), q[f"labels_{e[\'episode_index\']}"]) for e in es)\n', 1),
        ('                failed.append(f[-N_STEP:])',
         '                failed.append(f)  # Round04r: every frame of a failed episode (G_t is the lower bound <= V)', 1),
        ('        reproduces_round04p=reproduces,', '        reproduces_round04q=reproduces,', 1),
        ('        task_classes=all(.10 <= c["positive"] / c["frames"] < 1 for c in calibration.values()),',
         '        task_classes=len(support) == len(TASKS) and all(v["autonomous"][0] > 0 and v["autonomous"][1] > 0\n'
         '                                                         for v in support.values()),  # Round04r: both labels per task', 1),
        ('report = dict(kind="round04q-smoothed-labels-v1",', 'report = dict(kind="round04r-mc-labels-v1",', 1),
    ],
    "test_smooth_labels.py": [
        ('"""Synthetic checks for smooth_labels.py (CPU, no corpus): smoothing, exact zeros, zero floor, runs."""',
         '"""Synthetic checks for smooth_labels.py (CPU, no corpus): smoothing, exact zeros, zero floor, runs.\n\n'
         'Round04r copy: the same checks plus Monte Carlo advantages (no bootstrap; failed episodes never positive)."""', 1),
        ('    print("TEST_SMOOTH_LABELS_PASS")',
         '    # Round04r: N spans the episode -> A_t = G_t - V(o_t); a failed episode has G_t on the lower bound\n'
         '    from recap_value import normalized_returns\n'
         '    assert S.N_STEP >= 100_000\n'
         '    v = np.clip(np.linspace(-.7, -.3, 201) + rng.normal(0, .05, 201), low, 0)\n'
         '    a = terminal_advantages(v, 200, 200, True, S.N_STEP)\n'
         '    assert np.allclose(a, normalized_returns(200, 200, True)[:-1] - v[:-1])\n'
         '    f = terminal_advantages(S.smooth(v, e, S.WINDOW), 200, 200, False, S.N_STEP)\n'
         '    assert (f <= 1e-12).all()\n'
         '    print("TEST_SMOOTH_LABELS_PASS")', 1),
    ],
    "actor_from_base.py": [
        ('"""Round04q actor (copy of round-04p-paper/actor_from_base.py; only the labels and record names change).',
         '"""Round04r actor (copy of round-04q-smooth/actor_from_base.py; only the labels and record names change).\n\n'
         'Labels: round-04r-mc/labels (Monte Carlo advantages, N spans every episode; otherwise Round04q).\n'
         'Round04q text: Round04q actor (copy of round-04p-paper/actor_from_base.py; only the labels and record names change).', 1),
        ('"require passing hash-bound Round04q labels"', '"require passing hash-bound Round04r labels"', 1),
        ('kind="round04q-from-base-recap-actor-v1", stage="round04q"', 'kind="round04r-from-base-recap-actor-v1", stage="round04r"', 1),
        ('print("ROUND04Q_ACTOR_PASS"', 'print("ROUND04R_ACTOR_PASS"', 1),
    ],
    "arms.py": [
        ('"""Round04q evaluation populations (copy of round-04p-paper/arms.py; only the candidate names change).',
         '"""Round04r evaluation populations (copy of round-04q-smooth/arms.py; only the candidate names change).\n\n'
         'Round04q text: Round04q evaluation populations (copy of round-04p-paper/arms.py; only the candidate names change).', 1),
        ('"eval-round4q-development-candidate"', '"eval-round4r-development-candidate"', 1),
        ('"eval-round4q-confirmation-candidate"', '"eval-round4r-confirmation-candidate"', 1),
    ],
    "report.py": [
        ('"""Round04q policy-only results', '"""Round04r (copy of round-04q-smooth/report.py). Round04q text: Round04q policy-only results', 1),
        ('kind=f"round04q-{phase}-report-v1"', 'kind=f"round04r-{phase}-report-v1"', 1),
    ],
    "eval.bash": [
        ('# Round04q (copy of round-04p-paper/eval.bash; candidate names change)',
         '# Round04r (copy of round-04q-smooth/eval.bash; candidate names change).\n# Round04q text: Round04q (copy of round-04p-paper/eval.bash; candidate names change)', 1),
        ('label="eval-round4q-$phase-candidate-$task"', 'label="eval-round4r-$phase-candidate-$task"', 1),
    ],
    "probe_checkpoint.bash": [
        ('on one Round04q actor checkpoint', 'on one Round04r actor checkpoint', 1),
        ('round04q-actor ', 'round04r-actor ', 1),
    ],
    "run.bash": [
        ('# Round04q = Round04p with cleaned labels only (smooth_labels.py: Round04p critic values averaged over',
         '# Round04r = Round04q with Monte Carlo advantages (copy of round-04q-smooth/run.bash; names change).\n'
         '# Round04q text: Round04q = Round04p with cleaned labels only (smooth_labels.py: Round04p critic values averaged over', 1),
        ('indicator-probe-round04q-20k', 'indicator-probe-round04r-20k', 2),
        ('round04q-actor train', 'round04r-actor train', 1),
        ('indicator-probe-round04q.', 'indicator-probe-round04r.', 2),
        ('ROUND04Q_CANDIDATE_READY', 'ROUND04R_CANDIDATE_READY', 1),
    ],
    "../continue-round04q.bash": [
        ('# Round04q chain (Round04p with cleaned labels). Starts only when no Round04p/Round05p process is alive',
         '# Round04r chain (Round04q with Monte Carlo advantages; copy of continue-round04q.bash, names change).\n'
         '# Starts only when no Round04q process is alive. Round04q text: Round04q chain (Round04p with cleaned labels). Starts only when no Round04p/Round05p process is alive', 1),
        ('t="$e/round-04q-smooth"', 't="$e/round-04r-mc"', 1),
        ('round04q-supervisor.log', 'round04r-supervisor.log', 1),
        ('round04q-supervisor.lock', 'round04r-supervisor.lock', 1),
        ('step WAIT_NO_ROUND04P_ROUND05P\n'
         "while pgrep -f 'continue-round04p[.]bash|continue-round05p[.]bash|round-04p-paper/(run|eval)[.]bash|round-04p-paper/actor_from_base[.]py' >/dev/null; do",
         'step WAIT_NO_ROUND04Q\n'
         "while pgrep -f 'continue-round04q[.]bash|round-04q-smooth/(run|eval)[.]bash|round-04q-smooth/actor_from_base[.]py|round-04q-cfg/continue[.]bash' >/dev/null; do", 1),
    ],
}


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def render(name):
    text = (SRC / name).read_text()
    if sha(text) != PINNED[name]:
        raise SystemExit(f"{name}: Round04q source changed")
    for old, new, count in EDITS[name]:
        if text.count(old) != count:
            raise SystemExit(f"{name}: expected {count} occurrence(s) of {old[:60]!r}, found {text.count(old)}")
        text = text.replace(old, new)
    return text


def main(check=False):
    for name in PINNED:
        text = render(name)
        out = TARGET.get(name, HERE / name)
        if check:
            if out.read_text() != text:
                raise SystemExit(f"{name}: copy differs from its regeneration")
        else:
            if out.exists():
                raise SystemExit(f"{out}: already written")
            out.write_text(text)
            if name.endswith(".bash"):
                out.chmod(0o755)
        print(out.name, sha(text))


if __name__ == "__main__":
    main(check=sys.argv[1:] == ["--check"])
