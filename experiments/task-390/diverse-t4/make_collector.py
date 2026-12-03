"""Diverse-T4 test: the speed-diverse collector (TASK-390, Claude, 2026-12-03; user "이 논문이 효과가 있다는게 궁금한데 하나의
작업에 대해서 다양한 모션 동작으로 데이터를 쌓아서 확인해봐").

Renders collect_diverse.py and collect_diverse.sh from round-06-repeat/collect_repeats.{py,sh} (sha pinned) with only the
replacements in edits(); usage: make_collector.py [--check].
collect_diverse.py = the Round06 repeat collector (scene reset with the TRAIN scene seed, policy noise seeded with
noise_seed(seed, repeat), stock rollout with the official pre-action success check, stock dataset/manifest/terminal
validation) whose policy action stream is executed through TimeWarp(speed) with speed = SPEED[repeat]:
  repeat 10 11 12 13 14 15 -> speed 0.5 0.63 0.8 1.25 1.6 2.0 (log-symmetric around 1; geometric mean 1.00).
Policy time advances by `speed` per control step: arm targets (absolute joint positions, action columns 0-13) are linearly
interpolated between the two stream actions around it, gripper commands (14-15) come from the nearer one, and the policy is
queried with the current observation whenever the next stream action is needed (its own re-planning every 50 stream actions
then happens at the current state). speed 1 is the stock rollout exactly. The executed (warped) action is what the stock
rollout applies and records. The manifest gains behavior_perturbation; action_source stays "autonomous_policy" (the policy
drives every step; the perturbation is recorded beside it).
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
SOURCES = {
    "collect_diverse.py": ("round-06-repeat/collect_repeats.py", "dbed94313f44ab954e94b67e0e66b985f7a550a4fc4da8a839cb0e8866f634ca"),
    "collect_diverse.sh": ("round-06-repeat/collect_repeats.sh", "b8799a4192f0e73dc40d280dd13c8eefce2b1a40735434318e5317aa4789f660"),
}
WARP = '''NOISE_BASE = 70_000_000
SPEED = {10: 0.5, 11: 0.63, 12: 0.8, 13: 1.25, 14: 1.6, 15: 2.0}  # diverse-T4: repeat -> execution speed of the policy stream


class TimeWarp:
    """Execute the policy's own action stream at `speed` x its native rate (diverse-T4 behavior perturbation).

    Control step k shows stream time tau = k * speed. Arm targets (columns 0-13, absolute joint positions) are linearly
    interpolated between stream actions floor(tau) and floor(tau) + 1; gripper commands (14-15) come from the nearer one.
    pull(obs) returns the next stream action; it is called with the current observation whenever a new stream action is
    needed, so the policy re-plans (every n_action_steps stream actions) from the current state. speed 1 = stock rollout.
    """

    def __init__(self, pull, speed):
        if not 0.25 <= float(speed) <= 4:
            raise ValueError("speed out of range")
        self.pull, self.speed, self.stream, self.k = pull, float(speed), [], 0

    def __call__(self, obs):
        tau = self.k * self.speed
        i = int(np.floor(tau + 1e-9))
        f = tau - i
        f = 0.0 if f < 1e-9 else f
        while len(self.stream) <= i + (f > 0):
            a = np.asarray(self.pull(obs), dtype=np.float32).reshape(-1)
            if a.shape != (16,) or not np.isfinite(a).all():
                raise ValueError("Policy must produce a finite 16-D action")
            self.stream.append(a)
        out = self.stream[i].copy()
        if f > 0:
            nxt = self.stream[i + 1]
            out[:14] = ((1 - f) * self.stream[i][:14] + f * nxt[:14]).astype(np.float32)
            out[14:] = self.stream[i][14:] if f < .5 else nxt[14:]
        self.k += 1
        return out

    def describe(self):
        return {"kind": "time_warp_v1", "speed": self.speed, "control_steps": self.k, "stream_actions": len(self.stream),
                "arms": "linear interpolation of absolute joint targets 0-13", "grippers": "nearer stream action 14-15",
                "replanning": "policy queried with the current observation when the next stream action is needed"}
'''


def edits(name):
    if name == "collect_diverse.py":
        return [
            ('"""Round06 TRAIN collection:', '"""Diverse-T4 copy (diverse-t4/make_collector.py lists every change): the policy stream runs through '
                                            'TimeWarp(SPEED[repeat]).\nSource text: Round06 TRAIN collection:', 1),
            ("NOISE_BASE = 70_000_000\n", WARP, 1),
            ("    args = p.parse_args()\n",
             "    args = p.parse_args()\n    if not set(args.repeats) <= set(SPEED):\n        p.error(f\"diverse-T4 repeats must be in {sorted(SPEED)}\")\n", 1),
            ("                outcome, terminal = rollout(env, horizon, observe, select_action, record, arm_idx)\n",
             "                warp = TimeWarp(select_action, SPEED[repeat])  # diverse-T4\n"
             "                outcome, terminal = rollout(env, horizon, observe, warp, record, arm_idx)\n", 1),
            ('"repeat_collector_sha256": sha256(Path(__file__).resolve()), **outcome}',
             '"repeat_collector_sha256": sha256(Path(__file__).resolve()), "behavior_perturbation": warp.describe(), **outcome}', 1),
            ('print("RECAP_REPEAT_EPISODE", json.dumps({"path": str(final), "repeat": repeat, **outcome}), flush=True)',
             'print("DIVERSE_EPISODE", json.dumps({"path": str(final), "repeat": repeat, "speed": SPEED[repeat], **outcome}), flush=True)', 1),
        ]
    return [
        ("# Completion-receipt wrapper for collect_repeats.py", "# Completion-receipt wrapper for collect_diverse.py (diverse-t4 copy of round-06-repeat/collect_repeats.sh)", 1),
        ('"$here/collect_repeats.py"', '"$here/collect_diverse.py"', 1),
    ]


def render(name):
    src, digest = SOURCES[name]
    text = (E / src).read_text()
    if hashlib.sha256(text.encode()).hexdigest() != digest:
        raise SystemExit(f"{name}: source changed")
    for old, new, count in edits(name):
        if text.count(old) != count:
            raise SystemExit(f"{name}: expected {count} occurrence(s) of {old[:60]!r}, found {text.count(old)}")
        text = text.replace(old, new, count)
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
            if name.endswith(".sh"):
                out.chmod(0o755)
        print(name, hashlib.sha256(t.encode()).hexdigest())
