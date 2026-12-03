"""Read-only independent same-native-goal evidence audit. Never writes or launches."""
import json
import sys

import numpy as np
import evaluate as ev
from verify_promotion import paired as original_paired


def independent_gate(matrices):
    ev.need(set(matrices)==set(ev.ARMS) and all(m.shape==(10,20) and np.isin(m,[0,1]).all()
            for m in matrices.values()),'confirmation is not exactly 600 paired binary trials')
    a=original_paired(matrices['candidate'],matrices['R1'])
    b=original_paired(matrices['candidate'],matrices['B0'])
    passed=bool(a[0]>=4.999999 and a[1]>0 and b[0]>=0 and b[1]>-5)
    return dict(passed=passed,candidate_vs_R1_pp=[float(x)for x in a],candidate_vs_B0_pp=[float(x)for x in b])


def read_phase(phase,arms,reg,p):
    matrices,totals,hashes={},{},{}
    expected=reg['phases'][phase]['episodes_per_task']
    for arm in arms:
        rows=[]
        for task in ev.TASKS:
            folder=ev.HERE/phase/arm/task
            # Physical artifacts, exact commands, GPU receipt, control, timestamps,
            # and gates independently reread; no recorded totals accepted as data.
            ev.audit_task(phase,arm,task,reg,p)
            outcome=ev.load(folder/'episodes.json')
            ev.need([row['seed']for row in outcome]==reg['phases'][phase]['seeds'][task], 'changed independent pair order')
            ev.need(all(type(row['success'])is bool for row in outcome), 'nonboolean actual terminal')
            rows.append([row['success']for row in outcome])
            hashes[f'{phase}/{arm}/{task}']=ev.sha(folder/'receipt.json')
        matrix=np.asarray(rows,dtype=float)
        ev.need(matrix.shape==(10,expected),'incomplete independent phase')
        matrices[arm]=matrix
        totals[arm]=int(matrix.sum())
    return matrices,totals,hashes


def ensure_terminal():
    ev.need((ev.HERE/'completion.json').is_file(),'no completed Round03 physical evaluation proof')
    ev.need(not list(ev.HERE.glob('*-failure-*.json')),'scientific/operational failure is not completion')
    need=('development-report.json','development-pass.json','confirmation-report.json','public-ready.json','public-audit.json')
    ev.need(all((ev.HERE/name).is_file()for name in need),'incomplete upstream gate chain')


def verify_complete():
    ensure_terminal()
    reg,p=ev.plan()  # Rebuilds actual full training/cache/smoke lineage and original source seals.
    _,dev,hashes=read_phase('development',ev.ARMS,reg,p)
    dev_pass=dev['candidate']>dev['R1'] and dev['candidate']>=dev['B0']
    dev_report=dict(kind='round03-development-report-v1',plan_sha256=ev.sha(ev.PLAN),totals=dev,
                    criterion_passed=dev_pass,selection_only=True)
    ev.need(dev_pass and ev.load(ev.HERE/'development-report.json')==dev_report
            and ev.load(ev.HERE/'development-pass.json')==ev.development_pass(), 'unconfirmed developmental nomination')
    confirm,totals,meter_hashes=read_phase('confirmation',ev.ARMS,reg,p)
    hashes.update(meter_hashes)
    gate=independent_gate(confirm)
    expected=dict(kind='round03-confirmation-report-v1',plan_sha256=ev.sha(ev.PLAN),
                  candidate_vs_R1_pp=gate['candidate_vs_R1_pp'],candidate_vs_B0_pp=gate['candidate_vs_B0_pp'],
                  passed=gate['passed'],criteria=ev.RULE)
    ev.need(gate['passed'] and ev.load(ev.HERE/'confirmation-report.json')==expected
            and ev.load(ev.HERE/'public-ready.json')==ev.public_ready(), 'original paired confirmation criterion not proven')
    _,public,public_hashes=read_phase('public',('candidate',),reg,p)
    hashes.update(public_hashes)
    pub=dict(kind='round03-public-audit-v1',plan_sha256=ev.sha(ev.PLAN),canonical_episodes=500,
             model_sha256=p['policies']['candidate']['model_sha256'],successes=public['candidate'],no_promotion_claim=True)
    done=dict(kind='round03-completed-evaluation-v1',plan_sha256=ev.sha(ev.PLAN),
              public_audit_sha256=ev.sha(ev.HERE/'public-audit.json'),public_successes=public['candidate'],no_promotion_claim=True)
    ev.need(ev.load(ev.HERE/'public-audit.json')==pub and ev.load(ev.HERE/'completion.json')==done
            and len(hashes)==70,'inconsistent final immutable evidence')
    return dict(kind='native-objective-full-evidence-audit-v1',round=3,complete_evidence=True,
                learned_policy=p['policies']['candidate'],gates=gate,development_counts=dev,
                confirmation_counts=totals,confirmation_outcomes_per_policy=200,development_episodes=120,
                official_public_successes=public['candidate'],official_public_episodes=500,
                physical_evaluation_total=1220,metered_task_groups=70,receipt_sha256=hashes,
                completion_receipt_sha256=ev.sha(ev.HERE/'completion.json'),training=reg['lineage'],
                staged_only_no_policy_overwrite=True)


if __name__=='__main__':
    try:
        print(json.dumps(verify_complete(),indent=2,sort_keys=True))
    except (OSError,KeyError,ValueError) as exc:
        print('NOT_COMPLETION_EVIDENCE:',exc,file=sys.stderr)
        raise SystemExit(3)
