"""Pure data adapter. Never loads a model, changes a corpus, or starts training."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import numpy as np
H=Path(__file__).resolve().parent
E=H.parents[1]
ARCHIVE=E/'round-03-analysis/mixed-nominal-witness/cases.json'
TASKS=tuple(f'T{i}' for i in range(1,11))

def need(ok,message):
    if not ok:raise ValueError(message)

def load(p):return json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def validate_case(c,binding):
    p=Path(c['parent']);m=load(p/'manifest.json')
    need(m['split']=='train' and m['success_original'] is True and m['action_source']=='autonomous_policy'
         and m['task']==c['task'] and m['seed']==c['seed'] and m['instruction']==c['instruction'] and m['n_action_steps']==50
         and m['policy']['sha256']==binding['sha256'],'not original successful TRAIN producer')
    need(all(sha(f)==v for f,v in c['input_sha256'].items()),'raw hash changed')
    need(str(p/'manifest.json') in c['input_sha256'] and str(p/'execution.npz') in c['input_sha256'],'missing custody')
    h=hashlib.sha256()
    with np.load(p/'execution.npz',allow_pickle=False) as z:
        for key in ('states','actions'):
            a=np.asarray(z[key],dtype='<f4')
            need(a.shape==(c['original_preterminal_actions'],16) and np.isfinite(a).all(),'invalid raw controls')
            h.update(str(a.shape).encode());h.update(a.tobytes(order='C'))
    need(h.hexdigest()==c['numeric_sha256'] and m['executed_actions']==c['original_preterminal_actions'],'numeric/terminal mismatch')
    need(c['frames']==list(range(0,c['original_preterminal_actions']-49,50)) and c['frames'],'not full native clock bank')

def archived():
    s=load(ARCHIVE)
    need(sha(E/'round-03-training/corpus.json')==s['corpus_sha256'],'C947 changed')
    need(Counter(c['producer'] for c in s['cases'])=={'B0':117,'R3':21,'R4':22},'archive population changed')
    for c in s['cases']:validate_case(c,s['bindings'][c['producer']])
    return s

def future_r5(envelope,expected_sha256,expected_binding):
    """Only caller-pinned, fully completed all-50 envelope; never discovers live paths."""
    need(isinstance(expected_sha256,str) and len(expected_sha256)==64,'missing external seal')
    need(sha(envelope)==expected_sha256,'unsealed envelope')
    s=load(envelope)
    need(s['kind']=='sealed-r5-train-originals-v1' and s['production_complete'] is True
         and s['split']=='train' and s['producer']=='R5' and s['policy']==expected_binding,'not completed expected R5 TRAIN bank')
    rows=s['originals'];expected={(t,n) for t in TASKS for n in range(4040,4045)}
    need(len(rows)==50 and {(r['task'],r['seed']) for r in rows}==expected,'incomplete/duplicate original population')
    cases=[]
    for r in rows:
        p=Path(r['parent']);m=load(p/'manifest.json')
        need(type(r['success_original']) is bool and sha(p/'manifest.json')==r['manifest_sha256']
             and m['success_original'] is r['success_original'] and m['task']==r['task'] and m['seed']==r['seed']
             and m['split']=='train' and m['action_source']=='autonomous_policy' and m['n_action_steps']==50
             and m['policy']['sha256']==expected_binding['sha256'],'original population/source mismatch')
        if not r['success_original']:continue
        c=r['case']
        need(c['producer']=='R5' and (c['task'],c['seed'],c['parent'])==(r['task'],r['seed'],r['parent'])
             and sha(p/'manifest.json')==c['input_sha256'][str(p/'manifest.json')],'success case mismatch')
        # Full physical input list is required, not just nominal labels.
        required=[p/'manifest.json',p/'execution.npz',p/'terminal_observation.npz',p/'dataset/data/chunk-000/file-000.parquet']
        videos=sorted((p/'dataset/videos').rglob('*.mp4'))
        need(len(videos)==3 and all(str(f) in c['input_sha256'] for f in required+videos),'missing physical inputs')
        validate_case(c,expected_binding);cases.append(c)
    return cases,dict(envelope_sha256=expected_sha256,original_rows_retained=50,successes=len(cases),failures=50-len(cases),originals=rows)

def frame_stream(cases,ix,rng):
    while True:
        queues={i:rng.sample(cases[i]['frames'],len(cases[i]['frames'])) for i in ix}
        while any(queues.values()):
            groups={p:[] for p in sorted({cases[i]['producer'] for i in ix})}
            for i in ix:
                if queues[i]:groups[cases[i]['producer']].append(i)
            for ids in groups.values():rng.shuffle(ids)
            while any(groups.values()):
                producers=[p for p,ids in groups.items() if ids];rng.shuffle(producers)
                for p in producers:
                    i=groups[p].pop();yield i,queues[i].pop()

def _make(cases,bindings):
    need(len({(c['task'],c['seed']) for c in cases})==len(cases),'duplicate families')
    for c in cases:
        need(c['producer'] in bindings and c['task'] in TASKS and c['frames']==list(range(0,c['original_preterminal_actions']-49,50)) and c['frames'],'bad bank')
    rng=random.Random(18271);streams={};pop={};missing={}
    for t in TASKS:
        missing[t]=[p for p in ('R3','R4','R5') if not any(c['task']==t and c['producer']==p for c in cases)]
        for lane in ('old','recent'):
            ix=[i for i,c in enumerate(cases) if c['task']==t and (c['producer']=='B0')==(lane=='old')]
            if not ix:
                need(lane=='recent','missing B0 old bank')
                ix=[i for i,c in enumerate(cases) if c['task']==t and c['producer']=='B0']
            pop[t,lane]=ix;streams[t,lane]=frame_stream(cases,ix,rng)
    tasks=list(TASKS)*150;rng.shuffle(tasks);entries=[]
    for update,t in enumerate(tasks):
        for slot,lane in enumerate(('old','recent')):
            i,f=next(streams[t,lane]);c=cases[i];producer=c['producer'];index=len(entries)
            entries.append(dict(index=index,update=update,slot=slot,case_index=i,task=t,seed=c['seed'],frame=f,
                                requested_lane=lane,producer=producer,fallback=lane=='recent' and producer=='B0',
                                flow_rng_seed=891000+index,producer_path=bindings[producer]['path'],
                                producer_identity=bindings[producer]['sha256'],
                                teacher_text=c['instruction']+('' if producer=='B0' else '\nAdvantage: positive'),
                                student_text=c['instruction']+'\nAdvantage: positive'))
    coverage={}
    for (t,lane),ix in pop.items():
        rows=[e for e in entries if e['task']==t and e['requested_lane']==lane]
        pool={(i,f) for i in ix for f in cases[i]['frames']};observed=[(e['case_index'],e['frame']) for e in rows]
        need(len(set(observed[:min(150,len(pool))]))==min(150,len(pool)),'repeated frame before bank exhaustion')
        need(len({e['case_index'] for e in rows[:min(150,len(ix))]})==min(150,len(ix)),'repeated family before coverage')
        producers={cases[i]['producer'] for i in ix}
        need({e['producer'] for e in rows[:len(producers)]}==producers,'producer not covered before repeat')
        coverage[t+':'+lane]=dict(eligible_frames=len(pool),sampled_unique=len(set(observed)),unsampled_frames=len(pool-set(observed)),families=len(ix),sampled_families=len({e['case_index']for e in rows}),draws=150,producer_draws=dict(Counter(e['producer']for e in rows)))
    return dict(kind='future-mixed-nominal-schedule-feasibility-v1',production_enabled=False,optimizer_updates=0,
                cases=cases,bindings=bindings,entries=entries,coverage=coverage,missing_recent_producers=missing,
                fallback_rows=sum(e['fallback']for e in entries),counts=dict(Counter(e['producer']for e in entries)),
                no_corpus_rows_removed=True,source_sha256=sha(__file__))

def adapt(envelope=None,expected_sha256=None):
    s=archived();cases=list(s['cases']);future=None
    if envelope is not None:
        extra,future=future_r5(envelope,expected_sha256,s['bindings']['R5']);cases.extend(extra)
    else:
        need(expected_sha256 is None,'seal supplied without envelope')
    out=_make(cases,s['bindings'])
    out.update(archive_sha256=sha(ARCHIVE),corpus_sha256=s['corpus_sha256'],corpus_rows_retained=947,
               r5_loaded=future is not None,future_originals=future)
    return out

if __name__=='__main__':
    out=adapt()
    with (H/'witness.json').open('x') as f:json.dump(out,f,indent=2,sort_keys=True)
    print(json.dumps(dict(counts=out['counts'],fallback=out['fallback_rows'],coverage=out['coverage']),sort_keys=True))
