"""Guard against using a partial/operational failure as a scientific continuation."""
from full_behavior_collection import trigger
from next_behavior_collection import verify
import full_behavior_collection as f
import json
import pytest

def dump(p, x): p.write_text(json.dumps(x))

def test_rejection_binding(tmp_path, monkeypatch):
    monkeypatch.setattr(f,'D',tmp_path)
    assert trigger() is None
    fail=tmp_path/'scientific-failure-screen.json'
    report=tmp_path/'screen-report.json'
    d=dict(criterion_passed=False,totals=dict(R1=20,B0=21,candidate=19))
    dump(report,d)
    assert trigger() is None
    dump(fail,dict(kind='recap-scientific-failure-v1',phase='screen',no_public_evaluation_performed=True,details=dict(criterion_passed=False)))
    with pytest.raises(ValueError,match='unbound'):
        trigger()
    dump(fail,dict(kind='recap-scientific-failure-v1',phase='screen',no_public_evaluation_performed=True,details=d))
    # A matching status/report pair is insufficient; no official traces or usage receipts.
    with pytest.raises((ValueError,FileNotFoundError)):
        trigger()
    got=[]
    def check(phase,details):
        assert phase=='screen' and details==d
        got.append(1)
        return {'validated_tasks':30}
    monkeypatch.setattr(f,'_audit_terminal_trials',check)
    assert trigger()['independent_policy_trial_audit']['validated_tasks']==30 and got==[1]


def test_real_pilot_does_not_authorize_full_or_eval():
    p=verify()
    assert p['evaluation_ineligible'] and not p['policy_export_or_promotion']
    assert p['authorized_pilot_only']=={'T4':[4030],'T5':[4030],'T6':[4030]}
    assert all(x==list(range(4030,4035)) for x in p['reserved_full_train_cohort'].values())
