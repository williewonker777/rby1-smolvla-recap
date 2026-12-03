"""Independent actual801 pilot integration proof; never creates actor labels."""
import hashlib,json
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from round2_corpus import binding
O=Path(__file__).resolve().parent/'evidence';es=json.loads((O/'pilot-corpus.json').read_text())['episodes'];r=json.loads((O/'value/raw/raw-report.json').read_text());receipt=json.loads((O/'value/fit-receipt.json').read_text());torch.set_num_threads(2)
models={}
for fold in (0,1):
 d=torch.load(O/f'value/raw/value-fold-{fold}.pt',map_location='cpu',weights_only=False);m=nn.Sequential(nn.Linear(602,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,201));m.load_state_dict(d['model']);m.eval();models[fold]=(m,d['mean'],d['std'])
advs={};max_error=0.
with np.load(O/'value/raw/raw-diagnostics.npz') as z:
 for e in es:
  i=e['episode_index'];n=e['preterminal_actions'];h=e['horizon']
  with np.load(O/'features'/f'{i:04d}.npz') as c:
   assert str(c['binding'])==binding(e);x=c['x']
  task=np.zeros((len(x),10),np.float32);task[:,int(e['task'][1:])-1]=1;m,mean,std=models[r['family_folds'][e['family']]]
  with torch.no_grad():pred=(m((torch.from_numpy(np.concatenate([x,task],1))-mean)/std).softmax(-1)*torch.linspace(-1,0,201)).sum(-1).numpy()
  max_error=max(max_error,float(np.abs(pred-z[f'values_{i}']).max()));np.testing.assert_array_equal(pred,z[f'values_{i}'])
  low=-1+np.arange(n+1)/(2*h);v=np.clip(pred.astype(float),low,0);t=np.arange(n);end=np.minimum(t+50,n);a=-(end-t)/(2*h)-v[:-1];boot=end<n;a[boot]+=v[end[boot]]
  if not e['success']:a[~boot]-=.5
  advs[i]=a
for task,c in receipt['calibration'].items():
 pool=np.concatenate([advs[e['episode_index']] for e in es if e['task']==task and e['calibration']]);epsilon=max(1e-7,float(np.percentile(pool,60)));np.testing.assert_allclose(epsilon,c['epsilon'],atol=1e-15);assert int((pool>epsilon).sum())==c['positive']
assert not receipt['passed'] and not (O/'value/value-labels.npz').exists() and not (O/'value/value-report.json').exists()
result=dict(verified_raw_episode_predictions=len(es),max_error=max_error,latest_pilot_threshold_counts_verified=True,production_eligible=False,actor_outputs_absent=True,corpus_sha256=hashlib.sha256((O/'pilot-corpus.json').read_bytes()).hexdigest())
(O/'pilot-verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
