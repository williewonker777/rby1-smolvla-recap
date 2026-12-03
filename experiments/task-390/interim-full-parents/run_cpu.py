"""Frozen-code interim fit: independent of final registered training output."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

E=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent
W=E.parents[1]/'workspaces/task-387-rby1-smolvla-recap';P=W/'lightwheel_rby1_transfer'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CUDA must be hidden')
    for name,root in [('training-seal.sha256',E/'code'),('production-dependencies.sha256',P)]:
        for line in (E/'code'/name).read_text().splitlines():
            digest,path=line.split(maxsplit=1)
            assert sha(root/path)==digest,path
    corpus=json.loads((OUT/'corpus.json').read_text());corpus_hash=sha(OUT/'corpus.json')
    stage_hash=sha(OUT/'branch-index.json');cache=OUT/'features';cache.mkdir()
    import numpy as np
    for e in corpus['episodes']:
        i=e['episode_index'];src=E/'cache/features'/f'{i:04d}.npz'
        if i>=765 or not src.exists():continue
        with np.load(src) as z:
            assert str(z['binding'])==hashlib.sha256(json.dumps(e,sort_keys=True).encode()).hexdigest()
            assert z['x'].shape==(e['preterminal_actions']+1,592) and np.isfinite(z['x']).all()
        os.link(src,cache/src.name)
    code=E/'code/train-lib/iter_recap_value.py'
    started=time.time()
    for command in ('cache','fit'):
        with (OUT/f'{command}.log').open('x') as log:
            subprocess.run([sys.executable,str(code),command,'--corpus',str(OUT/'corpus.json'),
                '--cache',str(cache),'--output',str(OUT/'value')],stdout=log,stderr=subprocess.STDOUT,check=True)
    assert sha(OUT/'corpus.json')==corpus_hash and sha(OUT/'branch-index.json')==stage_hash
    report=json.loads((OUT/'value/value-report.json').read_text())
    assert report['updates_per_fold']==1600 and report['manifest_sha256']==corpus_hash
    for fold in report['folds']:assert not set(fold['train_families'])&set(fold['test_families'])
    assert all(x['episodes']==5 and x['seeds']==list(range(4025,4030)) for x in report['calibration'].values())
    receipt=dict(complete=True,intermediate_snapshot=True,final_registered_actor=False,
        corpus_sha256=corpus_hash,branch_index_sha256=stage_hash,episodes=len(corpus['episodes']),
        elapsed_seconds=time.time()-started,value_report_sha256=sha(OUT/'value/value-report.json'),
        viable=report['viable'],model_mae=report['model_mae'],constant_mae=report['constant_mae'],
        calibration_positive_share={t:v['positive']/v['frames'] for t,v in report['calibration'].items()},
        source_mae=report['source_mae'],normal_t1_grasp=report['normal_grasp_positive_support']['T1'])
    if report['viable']:
        with np.load(OUT/'value/value-labels.npz') as labels:
            assert len(labels.files)==2*len(corpus['episodes'])
            for e in corpus['episodes']:
                i=e['episode_index'];n=e['preterminal_actions']
                assert labels[f'labels_{i}'].shape==(n,) and labels[f'labels_{i}'].dtype==bool
                assert labels[f'values_{i}'].shape==(n+1,) and np.isfinite(labels[f'values_{i}']).all()
                if e.get('correction_verified'):assert labels[f'labels_{i}'][e['actor_start']:].all()
        assert sha(OUT/'value/value-labels.npz')==report['labels_sha256']
        receipt['labels_sha256']=report['labels_sha256']
    (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2),flush=True)

if __name__=='__main__':main()
