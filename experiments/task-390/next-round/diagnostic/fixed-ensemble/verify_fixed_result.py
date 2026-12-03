"""Independent metric/support reconstruction from retained ensemble predictions."""
import hashlib,json
from pathlib import Path
from collections import defaultdict
import numpy as np
O=Path(__file__).resolve().parent/'serialization-recovery';R=O.parents[2];E=R.parent
result=json.loads((O/'comparison.json').read_text());pre=json.loads((O/'preregistration.json').read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(O/'preregistration.json')==result['preregistration_sha256']
assert sha(O/'executed-code.py')==pre['code_sha256']
prior=Path(pre['inputs']['prior']);primary=Path(pre['inputs']['primary']);corpus=Path(pre['inputs']['corpus']);es=json.loads(corpus.read_text())['episodes'];old=json.loads((prior.parent/'corpus.json').read_text())['episodes']
assert result['weights']==[.5,.5] and not result['actor_labels_exported'] and not result['full_cohort_readiness']
for root in (prior,primary):
 p=json.loads((root/'preregistration.json').read_text());assert p['seed']==1000 and p['updates_per_fold']==1600
for path,digest in result['checkpoint_sha256'].items():assert sha(path)==digest
errors=defaultdict(list);advs={}
with np.load(O/'diagnostic-predictions.npz') as z:
 assert len(z.files)==802
 for e in es:
  i=e['episode_index'];n=e['preterminal_actions'];h=e['horizon'];v=z[f'values_{i}'];lo=-1+np.arange(n+1)/(2*h);assert np.all(v>=lo) and np.all(v<=0)
  target=(-(n-np.arange(n+1))-(0 if e['success'] else h))/(2*h)
  if i<798:errors[e['task']].append(float(np.abs(v-target).mean()))
  advantage=np.empty(n)
  for t in range(n):advantage[t]=(-50/(2*h)+v[t+50]-v[t]) if t+50<n else target[t]-v[t]
  advs[i]=advantage
  if e['source']=='autonomous' and not e['success']:assert np.all(advantage[-50:]<=1e-15)
 np.testing.assert_allclose(np.mean([np.mean(v) for v in errors.values()]),result['shared798_macro_mae']['ensemble'],atol=1e-15)
 for task,c in result['latest_calibration'].items():
  pool=np.concatenate([advs[e['episode_index']] for e in es if e['task']==task and e['calibration']]);threshold=max(1e-7,float(np.percentile(pool,60)));np.testing.assert_allclose(threshold,c['epsilon'],atol=1e-15);assert int((pool>threshold).sum())==c['positive']
 pool=np.concatenate([advs[e['episode_index']] for e in old if e['task']=='T1' and e['calibration']]);threshold=max(1e-7,float(np.percentile(pool,60)));flags=np.concatenate([advs[e['episode_index']][47:59]>threshold for e in old if e['task']=='T1' and e['source']=='oracle']);assert int(flags.sum())==552
receipt=dict(verified_episode_predictions=802,latest_thresholds_and_counts=True,old_R1_diagnostic_T1_positive=552,all_support_valid=True,fixed_checkpoint_hashes_unchanged=True,seed=1000,updates_per_fold=1600,selection_eligible=False,actor_labels_exported=False)
(O/'verification.json').write_text(json.dumps(receipt,indent=2));print(receipt)
