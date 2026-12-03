"""Audit-only reconciliation of three exact immutable receipt mtime discrepancies.

No producer, simulator, model forward, source edit, timestamp edit or data rewrite.
Only `finalize` may create the previously absent final cache index.
"""
import argparse
from pathlib import Path

import numpy as np
import cache_production as cp
import nominal_cache as c

SELF=Path(__file__).resolve()
FLAG='exact-three-receipt-mtime-v1'
PINS={
    'registration.json':'da571ec1b11eea10832c2e88b005b5e9903ed6a24c2bc9d9f753ff8185bf05be',
    'schedule.json':'d1625809214e1f17df8911ba327687f563b65710b62529258a374713e357cf1d',
    'production-started.json':'33fe138bc50ad3c82d1959265737b09e2eb07506e1342fd7ff388851b4244997',
    'producer-receipt.json':'f1dca87d523b28cf481e3a9f846281d7df885cda689e81f4cc99dcec6f200b78',
    'meter_sha256':'be6e4bba94eccaf9a470256e26aae6f9a751db58212a1f3700d119fc930af857',
    'command_sha256':'a19f7b9a3e9f03bb54173201c3240edb41d98772c8cef32425f5917522ff9598',
    'producer_source_sha256':'00785e1390c1538e90691f12de8c51df82ba2ba5fdf887aed5231b2c2a28693e',
}
WITNESS=c.E/'round-03-analysis/nominal-cache-clock-witness.json'
WITNESS_SHA='91829f97cfab6dfe113eb99397a3079bc9a00ace60ff4501013d3a2cedfedbc8'
EXACT_EXCEPTIONS={
    799:dict(update=799, completed_unix_ns=1795814154140250800,
             receipt_mtime_ns=1795814154140230749, delta_ns=20051,
             receipt_sha256='ec2a72d3a1582bd6da328896a0ea0b10f9e5f32d19d437419e6a58babb06e5e5'),
    818:dict(update=818, completed_unix_ns=1795814157164268290,
             receipt_mtime_ns=1795814157164212641, delta_ns=55649,
             receipt_sha256='fd2cb851692b5844c7979d15ed194efc1a5595e83463c8632ea4b7ad57d10258'),
    850:dict(update=850, completed_unix_ns=1795814162331266522,
             receipt_mtime_ns=1795814162331181703, delta_ns=84819,
             receipt_sha256='31a63d4ef81ec7047b9735cfe43b79a2d9ed5f278c5af1f23a63f64c7397b909'),
}
METER_PATH=cp.METER_PATH
COMMAND_PATH=cp.COMMAND_PATH
meter_evidence=cp.meter_evidence
step_paths=cp.step_paths


def verify_pins(root):
    for name in ('registration.json','schedule.json','production-started.json','producer-receipt.json'):
        c.need(c.sha(root/name)==PINS[name], 'not the specific originally completed cache: '+name)
    c.need(c.sha(cp.METER_PATH)==PINS['meter_sha256']
           and c.sha(cp.COMMAND_PATH)==PINS['command_sha256']
           and c.sha(Path(cp.__file__))==PINS['producer_source_sha256'], 'different original producer/meter/command')
    c.need(c.sha(WITNESS)==WITNESS_SHA, 'independent timestamp witness changed')
    w=c.load(WITNESS)
    observed=[{k:a[k] for k in EXACT_EXCEPTIONS[799]} for a in w['only_known_expected_anomalies']]
    c.need(w['kind']=='round03-actual-cache-receipt-filesystem-clock-witness-v1'
           and w['raw_assets_or_times_modified'] is False and w['actual_teacher_pairs']==1500
           and w['raw_hash_bindings_equal_all']==1500 and observed==list(EXACT_EXCEPTIONS.values())
           and w['producer_receipt_sha256']==PINS['producer-receipt.json']
           and w['registration_sha256']==PINS['registration.json']
           and w['meter_sha256']==PINS['meter_sha256'], 'independent witness does not reproduce original identities')


def verify_exact_receipt_timestamp(row,mtime,receipt_sha):
    update=row['update'];completed=row['completed_unix_ns']
    expected=EXACT_EXCEPTIONS.get(update)
    if expected is None:
        c.need(completed<=mtime, 'unexpected additional timestamp anomaly')
        return None
    actual=dict(update=update,completed_unix_ns=completed,receipt_mtime_ns=mtime,
                delta_ns=completed-mtime,receipt_sha256=receipt_sha)
    c.need(actual==expected and 0<actual['delta_ns']<100000,
           'known exception bytes/times/delta changed; no broad clock tolerance')
    return actual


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
    logical_previous=previous; anomalies=[]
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
               <=end['completed_unix_ns'] and rp.stat().st_mtime_ns<=end['completed_unix_ns']
               and logical_previous<=row['started_unix_ns'], 'per-pair receipt/hash/order mismatch')
        exception=verify_exact_receipt_timestamp(row,rp.stat().st_mtime_ns,c.sha(rp))
        if exception is not None:
            anomalies.append(exception)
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
        logical_previous=row['completed_unix_ns']
    c.need(end['step_receipts']==receipt_refs,'producer did not bind every exact auxiliary update')
    c.need(anomalies == list(EXACT_EXCEPTIONS.values()), 'not exactly the three original timestamp anomalies')
    return {'kind':'sealed-round03-nominal-cache-index-v1', 'count':c.STEPS,'auxiliary_rows':c.STEPS*2,
            'registration_sha256':c.sha(root/'registration.json'),
            'schedule_file_sha256':c.sha(root/'schedule.json'),'schedule_sha256':c.digest(s),
            'producer_receipt_sha256':c.sha(root/'producer-receipt.json'),
            'production_started_sha256':c.sha(root/'production-started.json'),
            'teacher_binding_sha256':c.digest(s['teacher']),'meter':meter,'steps':records,
            'optimizer_updates':0,'independently_verified':True,
            'filesystem_timestamp_reconciliation':FLAG,
            'reconciliation_evidence':{'kind':'specific-original-artifact-reconciliation-v1',
                'changed_relation':'row.completed_unix_ns <= step_receipt.stat().st_mtime_ns',
                'all_other_original_checks_preserved':True,
                'strict_logical_completed_to_next_started_order':True,
                'original_assets_and_times_modified':False,'new_teacher_runs':0,
                'exact_exceptions':anomalies,'original_bindings':PINS,
                'supplemental_witness_sha256':WITNESS_SHA,
                'audit_source_sha256':c.sha(SELF)}}


def audit(root=cp.DEFAULT_OUTPUT):
    root=cp.root_path(root)
    verify_pins(root)
    registration,schedule=cp.verify_registration(root)
    result=inspect_production(root,registration,schedule)
    return {'root':root,'schedule':schedule,'index':result}


def finalize(root=cp.DEFAULT_OUTPUT):
    root=cp.root_path(root)
    c.need(not (root/'cache-index.json').exists(), 'cache index already exists; use load_complete')
    bundle=audit(root)
    cp.save(root/'cache-index.json',bundle['index'])
    return bundle


def load_complete(root=cp.DEFAULT_OUTPUT):
    root=cp.root_path(root)
    recorded=c.load(root/'cache-index.json')
    c.need(recorded.get('filesystem_timestamp_reconciliation')==FLAG, 'missing named exact reconciliation flag')
    bundle=audit(root)
    c.need(recorded==bundle['index'], 'reconciled final index differs from complete independent audit')
    return bundle


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('op',choices=('check','finalize','verify'))
    parser.add_argument('--output',type=Path,default=cp.DEFAULT_OUTPUT)
    args=parser.parse_args()
    if args.op=='finalize':
        finalize(args.output)
        print('EXACT_RECONCILIATION_INDEX_SEALED',c.sha(args.output/'cache-index.json'))
    elif args.op=='verify':
        load_complete(args.output)
        print('EXACT_RECONCILIATION_INDEX_REVERIFIED')
    else:
        b=audit(args.output)
        print('AUDIT_ONLY_NO_INDEX_WRITE',b['index']['count'],b['index']['filesystem_timestamp_reconciliation'])


if __name__=='__main__':main()
