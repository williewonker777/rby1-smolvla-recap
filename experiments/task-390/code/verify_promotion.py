"""Audit a locked RECAP nomination. Incomplete evidence or regression is never a pass."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def load(path):
    return json.loads(path.read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def scores(directory, ids, base_sha, horizons):
    tasks = []
    for i in range(1, 11):
        t = f'T{i}'
        taskdir = directory/t
        rows, s = load(taskdir/'episodes.json'), load(taskdir/'summary.json')
        require([r['seed'] for r in rows] == ids and s['task'] == t and s['horizon_steps'] == horizons[t]
                and s['episodes'] == len(ids) and s['successes'] == sum(r['success'] for r in rows), t+' incomplete')
        require(sha(Path(s['policy_path'])/'model.safetensors') == base_sha, 'checkpoint mismatch '+t)
        for r in rows:
            require(r['task'] == t and type(r['success']) is bool, 'invalid outcome')
            with np.load(taskdir/f"episode_seed{r['seed']}.npz", allow_pickle=False) as tr:
                require(bool(tr['success'].item()) == r['success'] and tr['actions'].shape == (r['steps']-int(r['success']),16)
                        and np.isfinite(tr['actions']).all(), 'trace mismatch')
        tasks.append([r['success'] for r in rows])
    return np.array(tasks,dtype=float)


def paired(new, base):
    diff = new-base
    rng=np.random.default_rng(1000)
    means=np.array([diff[np.arange(len(diff))[:,None], rng.integers(diff.shape[1],size=diff.shape)].mean() for _ in range(10000)])
    return 100*diff.mean(), 100*np.quantile(means,.025)


def main():
    e = Path(__file__).resolve().parents[1]
    if len(sys.argv)!=2:
        raise ValueError('specify pinned round directory')
    d=e/sys.argv[1]
    p=load(e/'protocol.json'); nominee=load(d/'nomination.json')
    require(nominee['frozen_before_confirmation'] and nominee['protocol_sha256']==sha(e/'protocol.json'), 'nomination not sealed')
    evidence=load(d/'lineage-verification.json')
    require(evidence['fresh_verified_repairs']>=1 and evidence['new_autonomous_episodes']>=50
            and evidence['critic_refit_passed'] and evidence['actor_consumed_corrections']>0
            and evidence['all_train_only'] and evidence['same_parent_child_fold']
            and evidence['canonical_eval_hashes_pass'] and evidence['fixed_anchor_sha256']
            and evidence['candidate_sha256']==nominee['candidate_sha256'], 'scientific gates incomplete')
    h=load(e/'fixtures'/'eval_horizons.json')
    seeds=nominee['confirmation_seeds']
    require(len(seeds)==20 and len(set(seeds))==20 and all(9000<=s<10000 for s in seeds),'unapproved confirmation')
    if d.name=='round-01':
        require(seeds==p['confirmation']['seeds'],'changed confirmation cohort')
    b={k:scores(d/'confirm'/k,seeds,nominee[k+'_sha256'],h) for k in ('candidate','R1','B0')}
    r=paired(b['candidate'],b['R1']); b0=paired(b['candidate'],b['B0'])
    require(r[0]>=4.999999 and r[1]>0 and b0[0]>=0 and b0[1]>-5,'insufficient improvement '+str((r,b0)))
    pub=scores(d/'public'/'candidate',list(range(100000,100050)),nominee['candidate_sha256'],h)
    print('PROMOTION_VERIFIED',d.name,'vs_R1_pp,lower',r,'vs_B0_pp,lower',b0,'public',int(pub.sum()),'/500')


if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError,KeyError) as exc:
        print('NOT_VERIFIED:',exc,file=sys.stderr)
        raise SystemExit(1)
