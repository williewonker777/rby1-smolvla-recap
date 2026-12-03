import copy
import json
from pathlib import Path
import numpy as np
import pytest
import round2_repair as r


def test_genuine_latest_pilots_train_policy_binding():
    p=r.required_policy()
    truth={'T4':False,'T5':True,'T6':True}
    for t,success in truth.items():
        x=r.load(r.EXPL/'receipts'/f'{t}.json')
        m=r.load(Path(x['episode_dir'])/'manifest.json')
        r.check_outcome(m,t,4030,success,p)
        q=copy.copy(m);q['n_action_steps']=1
        with pytest.raises(ValueError,match='original stop rules'):
            r.check_outcome(q,t,4030,success,p)
        with pytest.raises(ValueError,match='original stop rules'):
            r.check_outcome(m,t,9360,success,p)
        with pytest.raises(ValueError,match='original stop rules'):
            r.check_outcome(m,t,4030,not success,p)


def test_composite_fixture_trigger_latest_adapter_preserves_two_measured_patterns():
    tests=(('T5','t5-partial-door-4026',4026,'iter_microwave_partial_plateau_v1',360),
           ('T6','t6-release-slip-4025',4025,'iter_appliance_release_slip_v1',135))
    for task,name,seed,kind,position in tests:
        d=r.S/'repairs'/name/'train'/task/f'seed-{seed}'
        m=r.load(d/'manifest.json')
        mods=r.collected_plugin(task)
        with np.load(d/'execution.npz',allow_pickle=False) as data:
            h=data['diagnostics']; c=[json.loads(v) for v in data['fixture_context']]
            for i in range(position):
                assert r.choose(mods,h[:i+1],c[:i+1],task)==(None,None), (task,i)
            idx, hit=r.choose(mods,h[:position+1],c[:position+1],task)
        assert idx==1 and hit['rule']==kind and hit==m['failure_proof']


def test_never_allows_latest_repair_before_complete_cohort(tmp_path,monkeypatch):
    d=tmp_path/'missing.json'
    monkeypatch.setattr(r,'COHORT',d)
    with pytest.raises(FileNotFoundError):
        r.scope_read()
    d.write_text(json.dumps({'kind':'latest-policy-pilot','rollouts_complete':False}))
    with pytest.raises(ValueError,match='incomplete'):
        r.scope_read()
