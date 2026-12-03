"""Independent fresh-checkpoint, projection, and actor-label contract verification."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
O=Path(__file__).resolve().parent;corpus_path=O.parent/'corpus.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
torch.set_num_threads(2)
es=json.loads(corpus_path.read_text())['episodes'];report=json.loads((O/'value-report.json').read_text());pre=json.loads((O/'preregistration.json').read_text())
assert report['viable'] and not report['selection_eligible'] and report['integration_only']
assert sha(corpus_path)==report['manifest_sha256']==pre['corpus_sha256']
assert sha(O/'value-labels.npz')==report['labels_sha256']
assert sha(O/'fit-receipt.json')==report['fit_receipt_sha256']
assert sha(O/'raw_value_fit.py')==pre['adapter_sha256']
assert report['updates_per_fold']==1600 and len(es)==798
models={}
for fold in (0,1):
 d=torch.load(O/f'raw/value-fold-{fold}.pt',map_location='cpu',weights_only=False);m=nn.Sequential(nn.Linear(602,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,201));m.load_state_dict(d['model']);m.eval();models[fold]=(m,d['mean'],d['std'])
for f in report['folds']:assert not set(f['train_families'])&set(f['test_families'])
advs={};max_error=0;new_records=[]
with np.load(O/'value-labels.npz') as labels,np.load(O/'raw/raw-diagnostics.npz') as raw:
 assert len(labels.files)==2*len(es)
 for e in es:
  i=e['episode_index'];n=e['preterminal_actions'];h=e['horizon'];fold=report['family_folds'][e['family']]
  assert e['family']==f"{e['task']}:{e['seed']}"
  with np.load(O/'features'/f'{i:04d}.npz') as cache:
   assert str(cache['binding'])==hashlib.sha256(json.dumps(e,sort_keys=True).encode()).hexdigest();x=cache['x']
   assert x.shape==(n+1,592) and np.isfinite(x).all()
  task=np.zeros((len(x),10),np.float32);task[:,int(e['task'][1:])-1]=1;x=torch.from_numpy(np.concatenate([x,task],axis=1));m,mean,std=models[fold]
  with torch.no_grad():pred=(m((x-mean)/std).softmax(-1)*torch.linspace(-1,0,201)).sum(-1).numpy()
  max_error=max(max_error,float(np.abs(pred-raw[f'values_{i}']).max()));np.testing.assert_array_equal(pred,raw[f'values_{i}'])
  lower=-1+np.arange(n+1)/(2*h);v=np.clip(pred.astype(float),lower,0);np.testing.assert_array_equal(v,labels[f'values_{i}']);assert np.all(v>=lower) and np.all(v<=0)
  t=np.arange(n);end=np.minimum(t+50,n);boot=end<n;a=-(end-t)/(2*h)-v[:-1];a[boot]+=v[end[boot]]
  if not e['success']:a[~boot]-=.5
  advs[i]=a
  if i>=795:
   root=Path(e['dataset_root']).parent;mfest=json.loads((root/'manifest.json').read_text());assert sha(root/'manifest.json')==e['source_manifest_sha256']
   assert mfest['prefix_actions']==e['actor_start'] and mfest['success_original']==e['success'] and mfest['executed_actions']==n
   assert e['correction_verified']==e['success'];new_records.append(dict(episode=i,task=e['task'],actor_eligible=e['correction_verified'],suffix_actions=n-e['actor_start']))
 for task,epsilon in report['thresholds'].items():
  pool=np.concatenate([advs[e['episode_index']] for e in es if e['task']==task and e['calibration']]);np.testing.assert_allclose(max(1e-7,float(np.percentile(pool,60))),epsilon,atol=1e-15)
 for e in es:
  i=e['episode_index'];f=advs[i]>report['thresholds'][e['task']]
  if e.get('correction_verified'):f[e['actor_start']:]=True
  assert labels[f'labels_{i}'].shape==(e['preterminal_actions'],);np.testing.assert_array_equal(f,labels[f'labels_{i}'])
  if e['source']=='autonomous' and not e['success']:assert not f[-50:].any()
result=dict(verified_episodes=len(es),max_checkpoint_prediction_error=max_error,exact_projected_predictions=True,exact_reconstructed_labels=True,new_source_records=new_records,selection_eligible=False,value_report_sha256=sha(O/'value-report.json'),labels_sha256=sha(O/'value-labels.npz'))
(O/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
