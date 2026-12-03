"""CPU test of collect_diverse.TimeWarp (diverse-T4, TASK-390, Claude 2026-12-03). Extracts the class source from
collect_diverse.py (no Isaac import) and checks: speed 1 = the stream itself; stream consumption = floor(k*speed)(+1);
linear arm interpolation; nearer-gripper rule; re-query only when a new stream action is needed; bad actions rejected."""
import ast
import math
from pathlib import Path

import numpy as np

src = (Path(__file__).resolve().parent / "collect_diverse.py").read_text()
mod = ast.parse(src)
ns = {"np": np}
for node in mod.body:
    if (isinstance(node, ast.ClassDef) and node.name == "TimeWarp") or (
            isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "SPEED" for t in node.targets)):
        exec(compile(ast.Module([node], []), "collect_diverse.py", "exec"), ns)
TimeWarp, SPEED = ns["TimeWarp"], ns["SPEED"]
assert SPEED == {10: 0.5, 11: 0.63, 12: 0.8, 13: 1.25, 14: 1.6, 15: 2.0}
assert abs(math.exp(np.mean(np.log(list(SPEED.values()))))) - 1 < 0.01  # log-symmetric


class Stream:
    def __init__(self):
        self.n, self.obs = 0, []

    def __call__(self, obs):
        self.obs.append(obs)
        a = np.zeros(16, np.float32)
        a[:14] = self.n * 0.01 + np.arange(14) * 0.1
        a[14] = 1.0 if self.n % 7 >= 3 else 0.0
        a[15] = 1.0
        self.n += 1
        return a


def run(speed, steps):
    s = Stream()
    w = TimeWarp(s, speed)
    return [w(k) for k in range(steps)], s, w


# speed 1: identity with the stream and one query per step with the current observation
out, s, w = run(1.0, 120)
ref = Stream()
for k, a in enumerate(out):
    assert np.array_equal(a, ref(k)), k
assert s.obs == list(range(120)) and w.describe()["stream_actions"] == 120

for speed in SPEED.values():
    out, s, w = run(speed, 300)
    ref = Stream()
    stream = [ref(None) for _ in range(800)]
    for k, a in enumerate(out):
        tau = k * speed
        i = int(math.floor(tau + 1e-9))
        f = tau - i if tau - i >= 1e-9 else 0.0
        exp = stream[i].copy()
        if f > 0:
            exp[:14] = (1 - f) * stream[i][:14] + f * stream[i + 1][:14]
            exp[14:] = stream[i][14:] if f < .5 else stream[i + 1][14:]
        assert np.allclose(a, exp, atol=1e-6), (speed, k)
    last_tau = 299 * speed
    need = int(math.floor(last_tau + 1e-9)) + (1 if last_tau - math.floor(last_tau + 1e-9) >= 1e-9 else 0)
    assert s.n == need + 1, (speed, s.n, need)
    # queries happen only at the step that first needs a new stream action, with that step's observation
    assert s.obs == sorted(s.obs) and len(s.obs) == s.n
    # arm targets advance `speed` times faster per control step on average
    rate = (out[-1][0] - out[0][0]) / 0.01 / 299
    assert abs(rate - speed) < 1e-3, (speed, rate)
    print(f"speed {speed}: stream actions {s.n} for 300 steps, rate {rate:.3f}")

try:
    TimeWarp(lambda o: np.full(16, np.nan, np.float32), 1.0)(0)
    raise SystemExit("NaN accepted")
except ValueError:
    pass
try:
    TimeWarp(lambda o: np.zeros(16), 9.0)
    raise SystemExit("speed accepted")
except ValueError:
    pass
print("TIMEWARP_TEST_PASS")
