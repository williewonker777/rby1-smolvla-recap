"""Matched TRAIN-only R5/R4 recovery-clock probe; no optimizer or simulator."""
import argparse
from collections import defaultdict
import hashlib
from itertools import product
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
sys.path.insert(0, str(E/'followup/code'))
import diagnose_actor_corrections as core
from audit_actor_correction_probe import verify_metric
REG = HERE/'cases.json'
INDEX = E/'round-03-repairs/repair-index.json'
CORPUS = E/'round-03-training/corpus.json'
PROOF = E/'round-03-training/actor-train-audit.json'
MODELS = {
    'R4': (E/'next-round/specialist-ready/deploy/pretrained_model', ('positive',)),
    'R5': (E/'round-03-training/actor-train-ready/deploy/pretrained_model', ('positive',)),
}
EXPECTED = {'R4':'80047244e29722068e9a865505450e9aeb52538795bb685bef80d1e9407cf842',
            'R5':'3df45e80205c817eea9c9b1ee62fa1f820414032249c0dfdd1ebf732c2305dcf'}
NOISE = (3119, 7231)
need = core.need


def binding():
    from collect_recap_rollouts import policy_identity
    ri, corpus, proof = map(core.load, (INDEX, CORPUS, PROOF))
    need(ri['complete'] and ri['corrected_successes'] == 23 and not ri['evaluation_use']
         and corpus['production_complete'] and proof['verified'] and proof['role'] == 'train'
         and proof['model_sha256'] == EXPECTED['R5'], 'TRAIN authorities invalid')
    models = {}
    for name, (path, _) in MODELS.items():
        identity = policy_identity(path)
        need(identity['files_sha256']['model.safetensors'] == EXPECTED[name], 'different frozen weights')
        models[name] = identity
    roots = {p['dataset_root']:p for p in corpus['episodes']}
    forks = []
    for r in ri['records']:
        if not r.get('original_success'):
            continue
        p, c = Path(r['parent']), Path(r['child'])
        pm, cm = core.load(p/'manifest.json'), core.load(c/'manifest.json')
        t = r['cut']
        ep = roots[str(c/'dataset')]
        need(r['verified_only_for_train'] and not r['evaluation_use'] and r['error'] == 0
             and r['actor_positive_eligible'] and r['teacher_actions'] >= 50
             and ep['success'] and ep['correction_verified'] and ep['actor_start'] == t
             and pm['split'] == cm['split'] == 'train' and not pm['success_original']
             and cm['success_original'] and cm['no_reset_after_takeover'] and cm['prefix_actions'] == t
             and pm['n_action_steps'] == cm['n_action_steps'] == 50
             and 4035 <= r['seed'] == pm['seed'] == cm['seed'] <= 4039
             and r['task'] == pm['task'] == cm['task']
             and pm['policy']['files_sha256']['model.safetensors'] == EXPECTED['R4']
             and cm['parent_manifest_sha256'] == core.sha(p/'manifest.json')
             and cm['parent_execution_sha256'] == core.sha(p/'execution.npz'), 'invalid actual repair')
        for rel, digest in r['files_sha256'].items():
            need(core.sha(c/rel) == digest, 'changed repair files')
        videos = sorted((p/'dataset/videos').rglob('*.mp4'))
        need(len(videos) == 3, 'missing actual cameras')
        files = [p/'manifest.json', p/'execution.npz', c/'manifest.json', c/'execution.npz',
                 p/'dataset/data/chunk-000/file-000.parquet', *videos]
        forks.append(dict(task=r['task'], seed=r['seed'], parent=str(p), child=str(c), frame=t,
                          preceding_50_grid=t//50*50, offset_in_50_grid=t%50,
                          in_R3_policy_training=False, in_R5_corpus=True,
                          teacher_actions=r['teacher_actions'], input_sha256={str(f):core.sha(f) for f in files}))
    need(len(forks) == 23 and sum(f['teacher_actions'] for f in forks) == 9111, 'settled all23/9111 mismatch')
    return dict(kind='r5-r4-matched-train-recovery-clock-v1', forks=forks, policies=models,
                source_sha256=core.sha(Path(__file__)), helper_sha256=core.sha(Path(core.__file__)),
                authority_sha256={str(p):core.sha(p) for p in (INDEX, CORPUS, PROOF)}, noise_seeds=list(NOISE),
                primary='Equal task macro teacher arm RMSE on shared min(25,50-offset) postfork actions; positive text both policies',
                windows=['fork first25','fork first50','preceding full50 mixed prefix+teacher','preceding residual teacher only'],
                limitation='TRAIN open-loop diagnostic, not success or reachable off-clock policy intervention; no tuning')


def audit(reg):
    res = core.load(HERE/'results.json')
    need(res['registration_sha256'] == core.sha(REG) and res['action_file_sha256'] == core.sha(HERE/'cpu-actions.npz')
         and res['actor_updates'] == 0 and not res['policy_eval_used'], 'results binding')
    rows = {(r['task'],r['seed'],r['policy'],r['point'],r['noise_seed']):r for r in res['cases']}
    need(len(rows) == len(res['cases']) == 184, 'missing matched predictions')
    values = defaultdict(list)
    independent = []
    keys = set()
    with np.load(HERE/'cpu-actions.npz', allow_pickle=False) as data:
        for f in reg['forks']:
            with np.load(Path(f['parent'])/'execution.npz') as p, np.load(Path(f['child'])/'execution.npz') as c:
                raw, teacher = p['actions'].copy(), c['actions'].copy()
            for model, pt in product(MODELS, core.POINTS):
                start = f['frame'] if pt == 'at_fork' else f['preceding_50_grid']
                off = f['frame']-start
                shared = min(25,50-f['offset_in_50_grid'])
                key = f"{model}_positive_{f['task']}_{f['seed']}_{pt}"
                keys.add(key)
                a = data[key]
                need(a.shape == (2,50,16) and np.isfinite(a).all(), 'invalid action tensor')
                for j,z in enumerate(NOISE):
                    r = rows[f['task'],f['seed'],model,pt,z]
                    need(r['action_sha256'] == hashlib.sha256(a[j].tobytes()).hexdigest()
                         and r['query_frame'] == start and r['teacher_onset_offset'] == off, 'wrong query timing')
                    verify_metric(r['schedule_aligned'], a[j,off:off+shared], raw[f['frame']:f['frame']+shared],teacher[f['frame']:f['frame']+shared])
                    for k in (10,25,50):
                        verify_metric(r['windows'][str(k)],a[j,:k],raw[start:start+k],teacher[start:start+k])
                    windows = {'shared':(off,shared), 'full50':(0,50), 'first25':(0,25), 'teacher_residual':(off,50-off)}
                    for window,(lo,n) in windows.items():
                        x,y,p = [v.astype(np.float64) for v in (a[j,lo:lo+n],teacher[start+lo:start+lo+n],raw[start+lo:start+lo+n])]
                        met = [float(np.sqrt(np.mean((x[:,:14]-y[:,:14])**2))),
                               float(np.sqrt(np.mean((x[:,:14]-p[:,:14])**2))),
                               float(np.mean((x[:,14:]>.5)!=(y[:,14:]>.5))),
                               float(np.sqrt(np.mean((p[:,:14]-y[:,:14])**2)))]
                        values[pt,window,f['task'],model].append(met)
                        independent.append(dict(task=f['task'],seed=f['seed'],model=model,point=pt,window=window,noise=z,n=n,metrics=met))
        need(set(data.files)==keys, 'unaccounted arrays')
    tasks = sorted({f['task'] for f in reg['forks']})
    by_task, macro = {}, {}
    for pt,window in product(core.POINTS,('shared','full50','first25','teacher_residual')):
        name=pt+':'+window
        by_task[name]={t:{m:np.mean(values[pt,window,t,m],axis=0).tolist() for m in MODELS} for t in tasks}
        macro[name]={m:np.mean([by_task[name][t][m] for t in tasks],axis=0).tolist() for m in MODELS}
    out=dict(verified=True, predictions=len(rows), forks=23, teacher_controls=9111, tasks=len(tasks),
             columns=['teacher_arm_rmse_rad','failed_parent_arm_rmse_rad','teacher_grip_mismatch_fraction','parent_teacher_arm_rmse_rad'],
             exact_fork_on_clock=sum(f['offset_in_50_grid']==0 for f in reg['forks']),
             by_task=by_task, task_macro=macro,
             r5_minus_r4_teacher_arm={k:v['R5'][0]-v['R4'][0] for k,v in macro.items()},
             results_sha256=core.sha(HERE/'results.json'), generalization_claim=False,
             warning='At-fork first25/50 are hypothetical immediate queries; preceding full50 mixes identical pre-fork prefix and teacher suffix. Only residual/shared align postfork teacher actions. No closed-loop success claim.')
    core.save_once(HERE/'independent-metrics.json',independent)
    core.save_once(HERE/'audit.json',out)
    print(out['r5_minus_r4_teacher_arm'], flush=True)


if __name__ == '__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('mode',choices=['bind','sample','audit']); args=ap.parse_args()
    if args.mode=='bind':
        core.save_once(REG,binding()); print('BOUND_ALL23_TRAIN',core.sha(REG),flush=True)
    else:
        reg=core.load(REG); need(reg==binding(),'frozen inputs changed')
        if args.mode=='sample':
            core.OUT,core.REG,core.ARM_SEEDS,core.MODELS=HERE,REG,NOISE,MODELS
            core.save_once(HERE/'results.json',core.sample(reg))
        else:
            audit(reg)
