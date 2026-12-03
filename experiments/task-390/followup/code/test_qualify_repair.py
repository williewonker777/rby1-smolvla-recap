"""Real trace and tamper checks for the follow-up audit, with no simulator."""
import copy
from pathlib import Path
import numpy as np
import pytest
from qualify_repair import S, get_detector, load, parents, preread, verify_arrays
from graft_verified_repairs import graft


A = S/'audited/t6-release-slip-4025.json'


@pytest.mark.skipif(not A.exists(), reason='requires completed real T6 audit')
def test_actual_repair_and_mutated_prefix():
    plan, _, collector = preread('t6-release-slip-4025')
    child = Path(load(A)['child'])
    parent, pm = parents('T6',4025)
    m = load(child/'manifest.json')
    assert plan['horizon'] == 428 and pm['success_original'] is False and m['success_original'] is True
    with np.load(child/'execution.npz',allow_pickle=False) as actual, np.load(parent/'execution.npz',allow_pickle=False) as source:
        d = dict(actual)
        out = verify_arrays(m, pm, d, source, get_detector(collector))
        assert out['cut']==135 and out['teacher_actions']==199
        bad = dict(d)
        bad['actions'] = d['actions'].copy()
        bad['actions'][17,0] += .01
        with pytest.raises(ValueError, match='changed prefix'):
            verify_arrays(m, pm, bad, source, get_detector(collector))
        bad_m = copy.deepcopy(m)
        bad_m['prefix_actions'] += 1
        with pytest.raises(ValueError, match='ownership receipt'):
            verify_arrays(bad_m, pm, d, source, get_detector(collector))


@pytest.mark.skipif(not A.exists(), reason='requires completed real T6 audit')
def test_graft_same_family_in_widely_separated_physical_ranges():
    from iter_recap_value import fold_for
    bundle = graft(['t6-release-slip-4025'])
    eps = bundle['episodes']
    e = eps[-1]
    assert len(eps)==796 and e['episode_index']==795 and e['family']=='T6:4025'
    assert e['actor_start']==135 and e['preterminal_actions']==334 and e['correction_verified'] and not e['calibration']
    [p] = [x for x in eps if x['family']==e['family'] and x['source']=='autonomous']
    assert not p['success'] and fold_for(e['family'])==fold_for(p['family'])
    assert e['numeric_sha256'] != p['numeric_sha256'] and e['terminal_sha256'] != p['terminal_sha256']
    assert set(e['video_sha256'])==set(p['video_sha256'])
    assert not bundle['followup']['selection_eligible']
