"""Actual projected labels and actual T4 physical input, tested without evaluation."""
import numpy as np
import pytest
from verify_round2_train import inspect_projected, load, E, S
from iter_recap_specialist import SpecialistView


def test_existing_full_798_exact_value_independent_round2_contract():
    p=S/'snapshots/appliances-three-audits'
    fixed=p/'projected-fit'
    eps=load(p/'corpus.json')['episodes']
    inspect_projected(eps,fixed/'value-labels.npz',load(fixed/'value-report.json'))


def test_constraint_rejects_impossible_pessimism(tmp_path):
    f=tmp_path/'bad.npz'
    np.savez_compressed(f,values_0=np.array([-.9,-1.0,-1.0]),labels_0=np.array([False,False]))
    e={'episode_index':0,'task':'T4','success':False,'source':'autonomous','horizon':2,'preterminal_actions':2}
    with pytest.raises(ValueError,match='infeasible'):
        inspect_projected([e], f, {'thresholds':{'T4':.01}})


def test_actual_new_both_t4_actor_boundaries(monkeypatch):
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    import random
    d=S/'snapshots/all-ten-repair-tasks/corpus.json'
    eps=load(d)['episodes']
    new=eps[-1]; parents=[p for p in eps if p['source']=='autonomous' and p['family']==new['family']]
    assert len(eps)==799 and new['correction_verified'] and new['source']=='scripted_recovery' and new['task']=='T4'
    assert len(parents)==1 and parents[0]['success'] is False
    assert new['actor_start']==186 and new['preterminal_actions']==372
    cfg={k:[i/15 for i in range(50)] for k in ('action',)}
    view=LeRobotDataset('local/latest-open-drawer',root=new['dataset_root'],delta_timestamps=cfg,video_backend='pyav')
    s=SpecialistView.__new__(SpecialistView)
    s.pools={'scripted_recovery':{'T4':[new]}}
    s.datasets={new['dataset_root']:view}
    s.labels={f"labels_{new['episode_index']}":np.r_[np.zeros(186,dtype=bool),np.ones(186,dtype=bool)]}
    s.episodes=eps
    monkeypatch.setattr(random,'choices',lambda *a,**k:['scripted_recovery'])
    monkeypatch.setattr(random,'choice',lambda a:a[0])
    monkeypatch.setattr(random,'random',lambda : .9)
    original=E/'autonomous/train/T4/seed-4025/execution.npz'
    with np.load(original,allow_pickle=False) as fail, np.load(S/'repairs/t4-contact-calibrated-4025/train/T4/seed-4025/execution.npz',allow_pickle=False) as win:
        assert np.array_equal(win['actions'][:186],fail['actions'][:186])
        assert not np.array_equal(win['actions'][186:372],fail['actions'][186:372])
        monkeypatch.setattr(random,'randrange',lambda a,b: a)
        first=s[0]
        assert first['action'].shape==(50,16) and not first['action_is_pad'].any()
        assert torch.allclose(first['action'],torch.from_numpy(win['actions'][186:236]),rtol=0,atol=1e-7)
        assert first['task'].endswith('Advantage: positive')
        monkeypatch.setattr(random,'randrange',lambda a,b:b-1)
        last=s[0]
        assert last['action_is_pad'].sum().item()==49
        assert torch.allclose(last['action'],torch.from_numpy(np.repeat(win['actions'][371:372],50,0)),rtol=0,atol=1e-7)
