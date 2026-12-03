"""Independent vectorized reconstruction of persisted diagnostic outputs."""
from pathlib import Path
import hashlib,json
import numpy as np
O=Path(__file__).resolve().parent;E=O.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
r=json.loads((O/'diagnostic-label-receipt.json').read_text());assert sha(O/'diagnostic-labels.npz')==r['labels_sha256'];assert sha(O/'comparison.json')==r['comparison_sha256']
es=json.loads((E/'round-01/corpus.json').read_text())['episodes'];assert sha(E/'round-01/corpus.json')==r['corpus_sha256'];c=json.loads((O/'comparison.json').read_text())
advantages={}
with np.load(E/'round-01/value/value-labels.npz') as original,np.load(O/'diagnostic-labels.npz') as diagnostic:
    assert len(diagnostic.files)==2*len(es)
    for e in es:
        i=e['episode_index'];n=e['preterminal_actions'];h=e['horizon'];v=original[f'values_{i}'].astype(float);lower=-1+np.arange(n+1)/(2*h)
        expected=np.clip(v,lower,0);p=diagnostic[f'values_{i}'];np.testing.assert_array_equal(p,expected)
        assert np.isfinite(p).all() and np.all(p>=lower) and np.all(p<=0)
        t=np.arange(n);end=np.minimum(t+50,n);k=end-t
        a=-k/(2*h)-p[:-1];boot=end<n;a[boot]+=p[end[boot]]
        if not e['success']:a[~boot]-=.5
        advantages[i]=a
    thresholds={task:max(1e-7,float(np.percentile(np.concatenate([advantages[e['episode_index']] for e in es if e['task']==task and e['calibration']]),60))) for task in c['calibration']}
    for task,value in thresholds.items():np.testing.assert_allclose(value,c['calibration'][task]['epsilon'],atol=1e-15)
    for e in es:
        i=e['episode_index'];expected=advantages[i]>thresholds[e['task']]
        if e.get('correction_verified'):expected[e['actor_start']:]=True
        np.testing.assert_array_equal(expected,diagnostic[f'labels_{i}'])
print('VERIFIED',len(es),'projected predictions/labels; support/thresholds/hash receipt; no fit')
(O/'verification.json').write_text(json.dumps(dict(verified_episodes=len(es),exact_prediction_match=True,exact_label_match=True,all_support_valid=True,eligibility=r['eligibility']),indent=2))
