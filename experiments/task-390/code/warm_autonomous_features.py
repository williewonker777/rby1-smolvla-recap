"""CPU-only prefetch using the sealed corpus record construction and decoder."""
import ast
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

E=Path(__file__).resolve().parents[1]
W=E.parents[1]/'workspaces/task-387-rby1-smolvla-recap'
P=W/'lightwheel_rby1_transfer'
STAGE=E/'cache/warm-autonomous'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def guard():
    if (E/'round-01/corpus.json').exists():
        raise RuntimeError('Formal corpus exists; leave cache ownership to formal worker')
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name)==os.getpid():continue
        try:cmd=(proc/'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError,PermissionError,ProcessLookupError):continue
        if any(x.endswith(b'/iter_recap_value.py') for x in cmd):
            raise RuntimeError('Formal value worker active')

def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CUDA must be hidden')
    STAGE.mkdir(exist_ok=True)
    lock=(STAGE/'lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    guard()
    seals={}
    for manifest,root in [(E/'code/training-seal.sha256',E/'code'),(E/'code/production-dependencies.sha256',P)]:
        seals[str(manifest)]=sha(manifest)
        for line in manifest.read_text().splitlines():
            digest,name=line.split(maxsplit=1)
            if sha(root/name)!=digest:raise RuntimeError(f'Seal mismatch {name}')
    sys.path[:0]=[str(E/'code/train-lib'),str(P/'vla_lab/scripts')]
    import iter_recap_corpus as corpus
    import iter_recap_value as value
    import numpy as np
    import torch
    torch.set_num_threads(2)
    # Execute the actual sealed AST record-building body, not a parallel schema.
    tree=ast.parse(Path(corpus.__file__).read_text())
    build=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='build')
    loop=next(n for n in build.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='task')
    inner=loop.body[0]
    record_code=compile(ast.fix_missing_locations(ast.Module(body=inner.body,type_ignores=[])),str(corpus.__file__),'exec')
    base=json.loads((E/'cache/base-corpus-verified.json').read_text())
    horizons={e['task']:e['horizon'] for e in base['episodes']}
    assert list(horizons)==[f'T{i}' for i in range(1,11)]
    old=W/'human-correction-study/control';recent=E/'autonomous'
    records=[];inputs={};missing=[];global_id=700
    for task in horizons:
        for seed in range(4020 if task in ('T1','T2','T3') else 4025,4030):
            root=(old if seed<4025 else recent)/'train'/task/f'seed-{seed}'
            if not (root/'manifest.json').exists():
                missing.append(dict(episode_index=global_id,task=task,seed=seed));global_id+=1;continue
            before=sha(root/'manifest.json')
            local=dict(old=old,recent=recent,horizons=horizons,task=task,seed=seed,eps=[])
            exec(record_code,corpus.__dict__,local)
            r=local['eps'][0];r['episode_index']=global_id
            if before!=sha(root/'manifest.json'):raise RuntimeError('Source changed during validation')
            inputs[str(root/'manifest.json')]=before;records.append(r);global_id+=1
    manifest=STAGE/'corpus.json'
    with manifest.open('x') as f:json.dump(dict(schema_version=1,episodes=records),f,indent=2)
    manifest_hash=sha(manifest)
    receipt=dict(pid=os.getpid(),cuda_visible_devices='',threads=2,seal_hashes=seals,
                 staging_manifest_sha256=manifest_hash,missing=missing,records=[],complete=False)
    started=time.time()
    def save():
        temp=STAGE/'receipt.tmp';temp.write_text(json.dumps(receipt,indent=2));os.replace(temp,STAGE/'receipt.json')
    save()
    for r in records:
        guard()
        value.cache(dict(episodes=[r]),STAGE/'features')
        f=STAGE/'features'/f"{r['episode_index']:04d}.npz"
        binding=hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest()
        with np.load(f) as z,np.load(r['terminal_path']) as terminal:
            if str(z['binding'])!=binding or z['x'].shape!=(r['preterminal_actions']+1,592) or not np.isfinite(z['x']).all():raise RuntimeError('Invalid cache array')
            np.testing.assert_array_equal(z['x'][-1],value.feature(terminal,terminal['state']))
        if sha(manifest)!=manifest_hash:raise RuntimeError('Staging manifest changed')
        for path,digest in inputs.items():
            if sha(path)!=digest:raise RuntimeError('Source manifest changed')
        guard()
        dest=E/'cache/features'/f.name
        try:
            os.link(f,dest)  # Atomic create-if-absent; never overwrite prior/formal bytes.
            status='published'
        except FileExistsError:
            if sha(dest)!=sha(f):raise RuntimeError(f'Existing cache collision {dest}')
            status='existing_identical'
        receipt['records'].append(dict(episode_index=r['episode_index'],task=r['task'],seed=r['seed'],
            sha256=sha(f),binding=binding,observation_rows=r['preterminal_actions']+1,status=status))
        save();print('WARM_PUBLISHED',r['episode_index'],r['task'],r['seed'],flush=True)
    receipt.update(complete=True,elapsed_seconds=time.time()-started,count=len(records),
                   observation_rows=sum(r['observation_rows'] for r in receipt['records']))
    save();print('WARM_COMPLETE',len(records),sha(STAGE/'receipt.json'),flush=True)

if __name__=='__main__':main()
