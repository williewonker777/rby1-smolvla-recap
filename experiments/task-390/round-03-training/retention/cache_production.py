"""Single immutable, metered B0-cache producer and independent completion verifier."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

import numpy as np
import torch
import nominal_cache as c

DEFAULT_OUTPUT = c.HERE / 'production'
LABEL = 'cache-round03-b0-nominal-flow'
COMMAND_PATH = c.E / 'logs' / (LABEL + '-command.txt')
METER_PATH = c.E / 'logs' / (LABEL + '-usage.json')
SELF = Path(__file__).resolve()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')


def command(root):
    return ['./run_python.sh', '-B', str(SELF), 'produce', '--output', str(Path(root).resolve())]


def source_hashes():
    paths = [SELF, c.HERE/'cache_production.bash', c.HERE/'nominal_cache.py',
             c.HERE/'cpu-witness.json', c.HERE/'test_cache_production.py',
             c.E/'runstage.bash', c.P/'run_python.sh', c.W/'train-env.bash', c.W/'lab-env.bash',
             c.P/'vla_lab/scripts/meter_human_study.py', c.P/'vla_lab/scripts/build_recap_mixed.py',
             c.P/'vla_lab/scripts/collect_recap_rollouts.py']
    return {str(p):c.sha(p) for p in paths}


def root_path(root):
    root = Path(root).resolve()
    # This implementation has one declared output location/label, not a sweep API.
    c.need(root == DEFAULT_OUTPUT.resolve(), 'unregistered production output')
    return root


def check():
    cases = c.eligible_cases()
    teacher = c.teacher_binding()
    witness = c.load(c.HERE/'cpu-witness.json')
    c.need(witness['teacher_binding'] == teacher and witness['cached_vs_fresh_max_error'] == 0
           and witness['stock_loss_reconstruction_max_error'] == 0 and witness['optimizer_updates'] == 0,
           'CPU compatibility witness differs from actual producer inputs')
    return c.make_schedule(cases, teacher, c.sha(c.CORPUS))


def register(root):
    root = root_path(root)
    c.need(not root.exists() and not list((c.E/'logs').glob(LABEL+'*')), 'previous registration/attempt; no reuse')
    schedule = check()
    sources = source_hashes()
    root.mkdir()
    save(root/'schedule.json', schedule)
    registered = time.time_ns()
    save(root/'registration.json', {
        'kind':'registered-round03-nominal-cache-production-v1', 'registered_unix_ns':registered,
        'output':str(root), 'label':LABEL, 'command':command(root), 'mode':'train',
        'schedule_file_sha256':c.sha(root/'schedule.json'), 'schedule_sha256':c.digest(schedule),
        'teacher_binding_sha256':c.digest(schedule['teacher']), 'source_sha256':sources,
        'count':c.STEPS, 'auxiliary_rows':c.STEPS*c.AUX_BATCH, 'device':'cuda:0',
        'metric':'sampled combined device memory', 'max_device_peak_mib':15000,
        'disk_reserve_bytes':18000000000, 'optimizer_updates':0,
        'outcomes_used':'117 original B0 successful TRAIN parents only; never evaluation',
        'partial_attempt_policy':'stop; no overwrite, replacement, implicit resume, skip or retry',
    })
    return verify_registration(root)


def verify_registration(root):
    root = root_path(root)
    r, s = c.load(root/'registration.json'), c.load(root/'schedule.json')
    c.need(r['kind']=='registered-round03-nominal-cache-production-v1' and r['output']==str(root)
           and r['label']==LABEL and r['mode']=='train' and r['command']==command(root)
           and r['count']==c.STEPS==1500 and r['auxiliary_rows']==3000 and r['device']=='cuda:0'
           and r['optimizer_updates']==0 and r['max_device_peak_mib']==15000
           and r['schedule_file_sha256']==c.sha(root/'schedule.json') and r['schedule_sha256']==c.digest(s)
           and r['teacher_binding_sha256']==c.digest(s['teacher'])
           and (root/'schedule.json').stat().st_mtime_ns <= r['registered_unix_ns']
           <= (root/'registration.json').stat().st_mtime_ns,
           'production registration/schedule drift')
    c.need(r['source_sha256']==source_hashes(), 'production code/witness/environment changed')
    c.verify_schedule(s, physical=True)
    return r,s


def require_live_meter(root, registration):
    c.need(COMMAND_PATH.is_file() and not METER_PATH.exists()
           and shlex.split(COMMAND_PATH.read_text())==['train',*command(root)]
           and COMMAND_PATH.stat().st_mtime_ns>=registration['registered_unix_ns'],
           'not a fresh exact metered production command')
    stage, meter = [], False
    pid = os.getppid()
    while pid > 1:
        proc=Path('/proc')/str(pid)
        args=(proc/'cmdline').read_bytes().split(b'\0')
        if str(c.E/'runstage.bash').encode() in args and LABEL.encode() in args:
            stage.append(pid)
        if b'vla_lab/scripts/meter_human_study.py' in args and str(c.E/'logs'/LABEL).encode() in args:
            meter=True
        pid=int(next(row.split()[1] for row in (proc/'status').read_text().splitlines() if row.startswith('PPid:')))
    lock=c.W/'human-correction-study/locks/simulator.lock'
    c.need(meter and stage and any((Path('/proc')/str(pid)/'fd/8').resolve()==lock.resolve()for pid in stage),
           'no live meter/runstage ancestor with actual shared GPU lock')


def step_paths(root, update):
    c.need(type(update) is int and 0<=update<c.STEPS, 'auxiliary update out of range')
    stem=f'step-{update:06d}'
    return root/'arrays'/(stem+'.npz'), root/'step-receipts'/(stem+'.json')


def produce(root):
    root=root_path(root)
    r,s=verify_registration(root)
    c.need({p.name for p in root.iterdir()}=={'registration.json','schedule.json'}, 'prior/partial production cannot resume')
    require_live_meter(root,r)
    c.need(torch.cuda.is_available() and torch.cuda.device_count()==1, 'requires one visible CUDA device')
    total=torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0,7*1024**3/total),0)
    started=time.time_ns()
    save(root/'production-started.json',{
        'registered_sha256':c.sha(root/'registration.json'), 'command_sha256':c.sha(COMMAND_PATH),
        'started_unix_ns':started, 'device':'cuda:0', 'allocator_cap_bytes':7*1024**3,
    })
    teacher=c.FrozenTeacher(s,'cuda:0')
    c.need(next(teacher.policy.parameters()).is_cuda, 'teacher not on declared CUDA device')
    records=[]
    for update in range(c.STEPS):
        entries=s['entries'][update*c.AUX_BATCH:(update+1)*c.AUX_BATCH]
        begin=time.time_ns()
        batch,noise,times,velocity,error=teacher.evaluate(entries)
        path,rp=step_paths(root,update)
        receipt=c.cache_write(path,s,entries,batch,noise,times,velocity)
        torch.cuda.synchronize()
        row={'update':update, 'arrays':str(path.relative_to(root)),
             'metadata':str(path.with_suffix('.json').relative_to(root)), 'receipt':receipt,
             'entries_sha256':c.digest(entries), 'started_unix_ns':begin,'completed_unix_ns':time.time_ns(),
             'stock_loss_reconstruction_max_error':error,'teacher_device':'cuda:0'}
        save(rp,row)
        records.append({'path':str(rp.relative_to(root)),'sha256':c.sha(rp)})
        del batch,noise,times,velocity
        if (update+1)%50==0:
            print('ACTUAL_NOMINAL_CACHE_PAIR',update+1,'/',c.STEPS,flush=True)
    c.need(all(not p.requires_grad for p in teacher.policy.parameters()), 'teacher unexpectedly unfrozen')
    del teacher
    torch.cuda.empty_cache()
    save(root/'producer-receipt.json',{
        'kind':'nominal-cache-producer-finished-v1','registration_sha256':c.sha(root/'registration.json'),
        'schedule_sha256':c.digest(s), 'count':len(records),'auxiliary_rows':len(records)*c.AUX_BATCH,
        'started_unix_ns':started,'completed_unix_ns':time.time_ns(), 'step_receipts':records,
        'optimizer_updates':0,'device':'cuda:0',
    })
    print('ACTUAL_NOMINAL_CACHE_PRODUCER_FINISHED',len(records),flush=True)


def meter_evidence(root,r):
    m=c.load(METER_PATH)
    begin=int(datetime.fromisoformat(m['started']).timestamp()*1e9)
    c.need(m['command']==command(root) and m['exit_code']==0 and m['error'] is None
           and type(m['samples']) is int and m['samples']>0
           and 0<m['device_peak_mib']<=r['max_device_peak_mib']
           and shlex.split(COMMAND_PATH.read_text())==['train',*command(root)]
           and r['registered_unix_ns']<=COMMAND_PATH.stat().st_mtime_ns<=begin
           and begin<=METER_PATH.stat().st_mtime_ns,
           'missing/failing/stale/mismatched production meter')
    return m,begin,{'path':str(METER_PATH),'sha256':c.sha(METER_PATH),
                   'command_path':str(COMMAND_PATH),'command_sha256':c.sha(COMMAND_PATH),
                   'device_peak_mib':m['device_peak_mib'],'samples':m['samples']}


def inspect_production(root,r,s):
    """Independently reread every array/metadata/receipt; never invoke a teacher."""
    expected_root={'schedule.json','registration.json','production-started.json',
                   'producer-receipt.json','arrays','step-receipts'}
    actual_root={p.name for p in root.iterdir()}
    c.need(actual_root in (expected_root,expected_root|{'cache-index.json'}), 'extra/partial production-root files')
    _,meter_start,meter=meter_evidence(root,r)
    begin=c.load(root/'production-started.json')
    end=c.load(root/'producer-receipt.json')
    c.need(begin['registered_sha256']==c.sha(root/'registration.json')
           and begin['command_sha256']==c.sha(COMMAND_PATH) and begin['device']=='cuda:0'
           and begin['allocator_cap_bytes']==7*1024**3
           and r['registered_unix_ns']<=meter_start<=begin['started_unix_ns']
           and begin['started_unix_ns']<=(root/'production-started.json').stat().st_mtime_ns
           and end['kind']=='nominal-cache-producer-finished-v1' and end['registration_sha256']==c.sha(root/'registration.json')
           and end['schedule_sha256']==c.digest(s) and end['count']==c.STEPS and end['auxiliary_rows']==c.STEPS*c.AUX_BATCH
           and end['started_unix_ns']==begin['started_unix_ns'] and end['optimizer_updates']==0 and end['device']=='cuda:0'
           and begin['started_unix_ns']<=end['completed_unix_ns']<=(root/'producer-receipt.json').stat().st_mtime_ns
           <=METER_PATH.stat().st_mtime_ns, 'producer lineage/timestamps drift')
    expected_arrays={f'step-{i:06d}{ext}'for i in range(c.STEPS)for ext in ('.npz','.json')}
    expected_receipts={f'step-{i:06d}.json'for i in range(c.STEPS)}
    c.need({p.name for p in (root/'arrays').iterdir()}==expected_arrays
           and {p.name for p in (root/'step-receipts').iterdir()}==expected_receipts,
           'missing/extra/partial cache artifacts')
    records=[]; receipt_refs=[]; previous=begin['started_unix_ns']
    for update in range(c.STEPS):
        path,rp=step_paths(root,update)
        row=c.load(rp); meta=c.load(path.with_suffix('.json'))
        entries=s['entries'][2*update:2*update+2]
        c.validate_entries(s,entries)
        c.need(row['update']==update and row['arrays']==str(path.relative_to(root))
               and row['metadata']==str(path.with_suffix('.json').relative_to(root))
               and row['entries_sha256']==c.digest(entries) and row['teacher_device']=='cuda:0'
               and 0<=row['stock_loss_reconstruction_max_error']<=1e-6
               and row['receipt']=={'arrays_sha256':c.sha(path),'metadata_sha256':c.sha(path.with_suffix('.json'))}
               and previous<=row['started_unix_ns']<=path.stat().st_mtime_ns
               <=path.with_suffix('.json').stat().st_mtime_ns<=row['completed_unix_ns']
               <=rp.stat().st_mtime_ns<=end['completed_unix_ns'], 'per-pair receipt/hash/order mismatch')
        c.need(meta['kind']=='nominal-b0-field-cache-v1' and meta['schedule_sha256']==c.digest(s)
               and meta['teacher_binding_sha256']==c.digest(s['teacher']) and meta['entries']==entries
               and meta['arrays_sha256']==c.sha(path) and meta['teacher_requires_grad'] is False
               and meta['storage_dtype']=='float32' and meta['velocity_original_dtype'] in ('torch.float32','torch.bfloat16','torch.float16')
               and all(len(meta[k])==2 and all(isinstance(v,str) and len(v)==64 for v in meta[k])
                       for k in ('physical_inputs_sha256','teacher_prompt_sha256')), 'per-pair field metadata mismatch')
        with np.load(path,allow_pickle=False)as arrays:
            c.need(set(arrays.files)=={'noise','time','velocity'} and
                   all(arrays[k].dtype==np.float32 and np.isfinite(arrays[k]).all()for k in arrays.files)
                   and arrays['noise'].shape==arrays['velocity'].shape==(2,50,32)
                   and arrays['time'].shape==(2,) and (arrays['time']>=.001).all() and (arrays['time']<=1).all(),
                   'invalid generated field arrays')
        ref={'path':str(rp.relative_to(root)),'sha256':c.sha(rp)}
        records.append(dict(row,step_receipt=ref));receipt_refs.append(ref)
        previous=rp.stat().st_mtime_ns
    c.need(end['step_receipts']==receipt_refs,'producer did not bind every exact auxiliary update')
    return {'kind':'sealed-round03-nominal-cache-index-v1', 'count':c.STEPS,'auxiliary_rows':c.STEPS*2,
            'registration_sha256':c.sha(root/'registration.json'),
            'schedule_file_sha256':c.sha(root/'schedule.json'),'schedule_sha256':c.digest(s),
            'producer_receipt_sha256':c.sha(root/'producer-receipt.json'),
            'production_started_sha256':c.sha(root/'production-started.json'),
            'teacher_binding_sha256':c.digest(s['teacher']),'meter':meter,'steps':records,
            'optimizer_updates':0,'independently_verified':True}


def finalize(root):
    root=root_path(root)
    c.need(not (root/'cache-index.json').exists(), 'cache already finalized; use verify')
    r,s=verify_registration(root)
    result=inspect_production(root,r,s)
    save(root/'cache-index.json',result)
    return result


def load_complete(root=DEFAULT_OUTPUT):
    root=root_path(root)
    r,s=verify_registration(root)
    index=c.load(root/'cache-index.json')
    c.need(index==inspect_production(root,r,s), 'sealed cache index differs from independent actual audit')
    return {'root':root,'schedule':s,'index':index}


def step_record(bundle,update):
    c.need(type(update)is int and 0<=update<c.STEPS and bundle['index']['count']==c.STEPS
           and bundle['index']['independently_verified'] is True, 'unverified/out-of-range cache request')
    row=bundle['index']['steps'][update]
    c.need(row['update']==update, 'cache index reordered')
    return {'path':bundle['root']/row['arrays'],'receipt':row['receipt'],
            'entries':bundle['schedule']['entries'][2*update:2*update+2]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('op',choices=('check','register','produce','finalize','verify'))
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    args=parser.parse_args()
    if args.op=='check':check();print('CACHE_PRODUCTION_READY_READ_ONLY')
    elif args.op=='register':register(args.output);print('CACHE_REGISTERED',c.sha(args.output/'registration.json'))
    elif args.op=='produce':produce(args.output)
    elif args.op=='finalize':finalize(args.output);print('CACHE_SEALED',c.sha(args.output/'cache-index.json'))
    else:load_complete(args.output);print('CACHE_INDEPENDENTLY_REVERIFIED')


if __name__=='__main__':main()
