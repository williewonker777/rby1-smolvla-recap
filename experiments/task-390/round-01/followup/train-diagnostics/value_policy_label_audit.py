"""Train-only descriptive audit; no fitting, evaluation, or label changes."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np

OUT=Path(__file__).resolve().parent
ROUND=OUT.parents[1];E=ROUND.parent
W=E.parents[1]/'workspaces/task-387-rby1-smolvla-recap'
sys.path[:0]=[str(E/'code/train-lib'),str(W/'lightwheel_rby1_transfer/vla_lab/scripts')]
from recap_value import normalized_returns,terminal_advantages
from iter_recap_corpus import validate_failure_proof

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def count(flags):
    flags=np.asarray(flags,dtype=bool)
    return dict(frames=len(flags),positive=int(flags.sum()),negative=int((~flags).sum()),positive_share=float(flags.mean()) if len(flags) else None)

def main():
    # Focused terminal math: no terminal bootstrap, failure penalty once.
    for ok in (False,True):
        v=np.full(76,-.2);a=terminal_advantages(v,75,100,ok,50)
        np.testing.assert_allclose(a[:25],-.25)
        np.testing.assert_allclose(a[25:],normalized_returns(75,100,ok)[25:-1]+.2)
        v[-1]=-.99;np.testing.assert_array_equal(a,terminal_advantages(v,75,100,ok,50))
    corpus_path=ROUND/'corpus.json';report_path=ROUND/'value/value-report.json';labels_path=ROUND/'value/value-labels.npz'
    corpus=json.loads(corpus_path.read_text());report=json.loads(report_path.read_text());episodes=corpus['episodes']
    assert sha(corpus_path)==report['manifest_sha256'] and sha(labels_path)==report['labels_sha256']
    prior=W/'runs/recap-pair/value';prior_report=json.loads((prior/'value_report.json').read_text())
    assert sha(prior/'oof_predictions.npz')==prior_report['oof_predictions_sha256']
    assert sha(prior/'advantage_labels.json')==prior_report['labels_sha256']
    old=defaultdict(list)
    for r in json.loads((prior/'advantage_labels.json').read_text())['rows']:old[r['episode_index']].append((r['index'],bool(r['indicator'])))
    old={i:np.array([v for _,v in sorted(rows)],bool) for i,rows in old.items()}
    buckets=defaultdict(list);effects=defaultdict(list);comparison=defaultdict(lambda:defaultdict(list));recomputed=0
    with np.load(labels_path) as labels,np.load(prior/'oof_predictions.npz') as prior_values:
        for e in episodes:
            i=e['episode_index'];n=e['preterminal_actions'];h=e['horizon'];f=labels[f'labels_{i}'];v=labels[f'values_{i}']
            assert f.shape==(n,) and v.shape==(n+1,) and np.isfinite(v).all()
            advantage=terminal_advantages(v,n,h,e['success'],50);expected=advantage>report['thresholds'][e['task']]
            if e.get('correction_verified'):expected[e['actor_start']:]=True
            np.testing.assert_array_equal(f,expected);recomputed+=1
            src=e['source'];outcome='success' if e['success'] else 'failure';start=e['actor_start'];t=np.arange(n)
            for phase,mask in [('all',t>=start),('early50',(t<50)&(t>=start)),('middle',(t>=50)&(t<n-50)&(t>=start)),('terminal50',(t>=n-50)&(t>=start))]:
                key=f"{e['task']}/{src}/{outcome}/{phase}";buckets[key].append(f[mask])
                if phase=='terminal50':
                    target=normalized_returns(n,h,e['success'])[:-1]
                    effects[key].append(dict(episode=i,horizon=h,frames=int(mask.sum()),positive=int(f[mask].sum()),
                        mean_value=float(v[:-1][mask].mean()),mean_true_return=float(target[mask].mean()),
                        mean_advantage=float(advantage[mask].mean()),positive_with_nonpositive_estimated_advantage=int((f[mask]&(advantage[mask]<=0)).sum())))
            if i<700:
                assert len(old[i])==n
                old_adv=terminal_advantages(prior_values[f'episode_{i}'],n,h,e['success'],50)
                old_threshold=prior_report['gate']['thresholds'][e['task']]['epsilon']
                np.testing.assert_array_equal(old[i],old_adv>old_threshold)
                for phase,mask in [('all',t>=0),('early50',t<50),('terminal50',t>=n-50),('audit_grasp_window',(t>=47)&(t<59))]:
                    key=f"{e['task']}/{src}/{outcome}/{phase}";q=comparison[key]
                    q['r1'].append(old[i][mask]);q['r3'].append(f[mask]);q['flipped_positive'].append(~old[i][mask]&f[mask]);q['flipped_negative'].append(old[i][mask]&~f[mask])
        # Certified failed-grasp proof windows, never label generic time as a grasp.
        parents={e['family']:e for e in episodes if e['source']=='autonomous'};windows=[]
        for e in episodes:
            if e['source']!='scripted_recovery':continue
            root=Path(e['dataset_root']).parent;m=json.loads((root/'manifest.json').read_text())
            assert sha(root/'manifest.json')==e['source_manifest_sha256']
            if m['failure_proof']['rule']!='iter_repair_empty_grasp_retreat_v1':continue
            parent=parents[e['family']];cut=e['actor_start'];lo=cut-m['failure_proof']['window'];idx=np.arange(lo,cut)
            parent_root=Path(parent['dataset_root']).parent
            assert sha(parent_root/'manifest.json')==m['parent_manifest_sha256']
            assert sha(parent_root/'execution.npz')==m['parent_execution_sha256']
            with np.load(root/'execution.npz') as execution,np.load(parent_root/'execution.npz') as original:
                validate_failure_proof(m,execution,cut,e['preterminal_actions'])
                np.testing.assert_array_equal(execution['actions'][:cut],original['actions'][:cut])
                replay_error=float(np.abs(execution['states'][:cut+1]-original['states'][:cut+1]).max())
                assert replay_error<=.05
                assert np.all(execution['controller'][idx]==0)
                assert execution['diagnostics'].shape[1]==13
                part=execution['diagnostics'][lo:cut+1]
            pf=labels[f"labels_{parent['episode_index']}"][idx];cf=labels[f"labels_{e['episode_index']}"][idx]
            windows.append(dict(task=e['task'],seed=e['seed'],parent_episode=parent['episode_index'],child_episode=e['episode_index'],
                child_success=e['success'],start=lo,stop_exclusive=cut,parent_labels=count(pf),child_prefix_labels=count(cf),
                child_prefix_actor_excluded=True,max_parent_replay_state_error=replay_error,object_z_change=float(part[-1,6]-part[0,6]),tcp_z_change=float(part[-1,3]-part[0,3]),
                manifest_sha256=sha(root/'manifest.json')))
    feature_motion=[]
    for e in episodes:
        if e['source']!='autonomous' or e['success']:continue
        cache=E/'cache/features'/f"{e['episode_index']:04d}.npz"
        with np.load(cache) as z:
            assert str(z['binding'])==hashlib.sha256(json.dumps(e,sort_keys=True).encode()).hexdigest()
            x=z['x'];n=e['preterminal_actions'];a=x[n-50:n];b=x[n-100:n-50]
            feature_motion.append(dict(episode=e['episode_index'],task=e['task'],horizon=e['horizon'],
                normalized_50step_cost=50/(2*e['horizon']),
                rgb_grid_50step_rms=float(np.sqrt(np.mean((a[:,:576]-b[:,:576])**2))),
                state_50step_rms=float(np.sqrt(np.mean((a[:,576:]-b[:,576:])**2)))))
    summaries={k:count(np.concatenate(v)) for k,v in buckets.items()}
    comparisons={k:{name:count(np.concatenate(values)) for name,values in group.items()} for k,group in comparison.items()}
    result=dict(scope='TRAIN ONLY; finalized R3 corpus vs original R1 shared700; no screen/confirm/public data read',
        source_hashes={str(p):sha(p) for p in (corpus_path,report_path,labels_path,prior/'advantage_labels.json',prior/'oof_predictions.npz',prior/'value_report.json')},
        failure_tail_feature_motion=feature_motion,focused_terminal_math_passed=True,recomputed_r3_episode_labels=recomputed,recomputed_r1_episode_labels=len(old),
        by_task_source_outcome_phase=summaries,shared700_comparison=comparisons,terminal_episode_effects=dict(effects),
        certified_failed_grasp_windows=windows,horizon_steps={e['task']:e['horizon'] for e in episodes},
        threshold_r3=report['thresholds'],threshold_r1={t:v['epsilon'] for t,v in prior_report['gate']['thresholds'].items()})
    (OUT/'value_policy_label_audit.json').write_text(json.dumps(result,indent=2))
    lines=['# Train-only value/conditioning audit','',
        'Scope: finalized round-01 R3 training corpus only; original R1 comparison uses the identical first 700 trajectories. No screen, confirm, public, or development outcomes were read. This is descriptive evidence, not a policy-effect experiment.','',
        f'Validation: exact regeneration of all {recomputed} R3 and {len(old)} R1 episode label arrays; manifest/label/prediction hashes checked; terminal math tests passed.','',
        '## Certified failed approaches',
        f"Across {len(windows)} certified failed-grasp windows, failed-parent labels are positive on {sum(w['parent_labels']['positive'] for w in windows)}/{sum(w['parent_labels']['frames'] for w in windows)} frames. These windows have closed-gripper empty retreats and little object lift, not a guessed time-only stage.",
        f"The evidence is measured on replayed prefixes: parent action arrays match exactly, maximum observed proprioceptive replay error is {max(w['max_parent_replay_state_error'] for w in windows):.6g}. This does not independently compare every hidden simulator state. Successful-child prefixes can legitimately have different hindsight values; they are excluded from actor sampling.",'',
        '## Shared-700 failed terminal tails','',
        '| Task | Horizon | 50-step normalized cost | R1 positive / frames | R3 positive / frames |',
        '|---|---:|---:|---:|---:|']
    for task in sorted(result['horizon_steps'],key=lambda t:int(t[1:])):
        c=comparisons.get(f'{task}/autonomous/failure/terminal50')
        if c:lines.append(f"| {task} | {result['horizon_steps'][task]} | {50/(2*result['horizon_steps'][task]):.5f} | {c['r1']['positive']}/{c['r1']['frames']} | {c['r3']['positive']}/{c['r3']['frames']} |")
    failure_tails=[x for k,v in effects.items() if '/autonomous/failure/' in k for x in v]
    lines += ['',f"Across all finalized autonomous failures (including newly collected parents), the terminal-50 region is positive on {sum(x['positive'] for x in failure_tails)}/{sum(x['frames'] for x in failure_tails)} frames. Only {sum(x['positive_with_nonpositive_estimated_advantage'] for x in failure_tails)} of these positive frames have nonpositive estimated advantage: negative thresholds alone do not explain the effect."]
    normal=comparisons['T1/oracle/success/audit_grasp_window']
    lines += ['',f"The fixed T1 oracle t47..58 audit window changed from {normal['r1']['positive']}/600 to {normal['r3']['positive']}/600 positive. This shows restored support, not semantic grasp recognition across all tasks.",'',
        '## Mechanism: evidence versus inference',
        '- Evidence: for the final 50 actions there is no bootstrap. Advantage equals the true task-scaled remaining return minus the current OOF value. A failing horizon has return near -0.5, but many predicted values are more negative; their residual is positive. Individual values/returns and counts are in terminal_episode_effects. The failure penalty is applied once; no unfilled arrays or off-by-one terminal error was found.',
        '- Evidence: 50-step time cost shrinks with task horizon, while failure carries a fixed normalized -0.5 terminal penalty. Per-task thresholds can also be negative. Thus positive conditioning is a relative-advantage class, not a success or valid-grasp class. Most positive failure tails here have truly positive estimated advantages, not merely negative-threshold inclusion.',
        '- Evidence: R1-to-R3 changes combine different critic representations/training populations and different calibration populations (R1 original autonomous vs R3 latest autonomous). Shared-frame comparisons control observations, not these causes. They do not isolate which change caused the flips.',
        '- Inference: snapshot-only value features can alias successful progress, empty retreats, and stalled states; compressed RGB grids can further lose grasp detail. Cache motion diagnostics are provided but do not establish perceptual aliasing causally. No policy regression or evaluation success claim follows from this audit.','',
        '## Single next critic improvement',
        'Most defensible next experiment: replace the snapshot MLP with a temporally conditioned critic over causal RGB-grid/proprioceptive history (no privileged state, outcomes, or elapsed-step input). Preserve true outcomes, task scaling, OOF family isolation and the registered advantage rule. The evidence motivating temporal context is positive conditioning during measured empty retreats plus large failure-tail value bias. Pre-register phase-stratified OOF calibration checks alongside global MAE before fitting; do not tune from evaluation results. This is a hypothesis, not a guaranteed fix: an unobserved finite-horizon clock can remain aliased even with temporal context. Do not blanket-relabel failed episodes negative or mask errors using newly selected thresholds.','',
        'All detailed counts, frame flips, source/outcome strata, physical proof joins, tail feature-motion summaries, and source hashes are in value_policy_label_audit.json.']
    (OUT/'value_policy_label_audit.md').write_text('\n'.join(lines)+'\n')
    print('RECOMPUTED',recomputed,'R3;',len(old),'R1; CERTIFIED_WINDOWS',len(windows))
    for w in windows:print('FAILED_GRASP',w['task'],w['seed'],w['parent_labels'])

if __name__=='__main__':main()
