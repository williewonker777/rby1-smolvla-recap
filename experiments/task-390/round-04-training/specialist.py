"""Round04 RECAP specialist: the unchanged iter_recap_specialist trainer with one change.

Change (the only one): per-sample source mixture oracle/autonomous/verified
teacher-recovery = 0.60/0.15/0.25 instead of 0.70/0.25/0.05.

Why: B1, R1 and R3-R5 all sit near 43-49% against B0's ~58% (public, TRAIN and
DEV rollouts agree), so the policy's own rollouts pull the actor down, while
at 5% the verified recovery suffixes reach the optimizer about 0.04 times per
frame and cannot change behavior. Labels, 30% indicator dropout, anchor, LR,
warmup, 1,500 updates, batch 16, seed and positive-only deployment are unchanged.
"""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
P = E.parents[1] / "workspaces/task-387-rby1-smolvla-recap/lightwheel_rby1_transfer"
sys.path[:0] = [str(E / "code/train-lib"), str(P / "vla_lab/scripts"), str(P / "scripts")]

import iter_recap_specialist as S  # noqa: E402

SOURCES = ("oracle", "autonomous", "scripted_recovery")
WEIGHTS = (0.60, 0.15, 0.25)


def getitem(self, index):
    """Copy of SpecialistView.__getitem__ with WEIGHTS in place of (.70, .25, .05)."""
    import torch
    if not 0 <= index < len(self):
        raise IndexError(index)
    source = random.choices(list(SOURCES), list(WEIGHTS))[0]
    task = random.choice(sorted(self.pools[source]))
    e = random.choice(self.pools[source][task])
    t = random.randrange(e['actor_start'], e['preterminal_actions'])
    item = dict(self.datasets[e['dataset_root']][e['row_start'] + t])
    if (int(item['episode_index']) != e['physical_episode_index'] or
            int(item['frame_index']) != t or item['task'] != e['instruction']):
        raise ValueError('Physical episode identity mismatch')
    pad = torch.arange(50) + t >= e['preterminal_actions']
    action = item['action'].clone()
    if action.shape != (50, 16) or not torch.isfinite(action).all():
        raise ValueError('Invalid action chunk')
    action[pad] = action[int((~pad).sum()) - 1].clone()
    item['action'], item['action_is_pad'] = action, pad
    flag = int(self.labels[f"labels_{e['episode_index']}"][t])
    if source == 'scripted_recovery' and e.get('correction_verified', e.get('success', True)) and flag != 1:
        raise ValueError('Correction not positive')
    item['iter_global_episode'] = e['episode_index']
    item['iter_family'] = e['family']
    item['iter_source'] = source
    item['iter_task'] = task
    item['iter_verified'] = int(source == 'scripted_recovery')
    if random.random() >= .3:
        item['task'] += '\nAdvantage: ' + ('positive' if flag else 'negative')
    return item


S.SpecialistView.__getitem__ = getitem


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('base', 'replay', 'output', 'corpus', 'labels', 'value-report', 'anchor-receipt'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--steps', type=int, default=1500)
    p.add_argument('--warmup', type=int, default=100)
    p.add_argument('--lr', type=float, default=8e-6)
    a = p.parse_args()
    S.run(a)
    record = json.loads((a.output / 'actor_run.json').read_text())
    counts = record['optimizer_consumed_counts']
    drawn = {s: counts.get(s, 0) for s in SOURCES}
    method = dict(kind='round04-specialist-method-v1', sampling_weights=dict(zip(SOURCES, WEIGHTS)),
                  drawn=drawn, updates=counts['updates'], steps=a.steps, warmup=a.warmup, lr=a.lr,
                  unchanged='labels, 30% dropout, anchor, batch 16, seed 1000, positive-only deployment')
    (a.output / 'round04-method.json').write_text(json.dumps(method, indent=2) + '\n')
    print('ROUND04_SPECIALIST', json.dumps(drawn), flush=True)
