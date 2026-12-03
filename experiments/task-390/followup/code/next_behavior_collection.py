"""Registered training-only exploration of the frozen previous specialist."""
import argparse
from hashlib import file_digest
from pathlib import Path
import time

from collect_recap_rollouts import policy_identity
from build_recap_mixed import rollout_records
from qualify_repair import E, S, load, need, save_new

D = E/'round-01'
MODEL = D/'specialist-ready/deploy/pretrained_model'
R = S/'next-behavior'
PLAN = R/'registration.json'
TASKS = tuple(f'T{i}' for i in range(1, 11))
SEEDS = tuple(range(4030, 4035))
PILOT = ('T4', 'T5', 'T6')
PINNED_IDENTITY = '0418e74c3d07188c9d2c5f55a246c08bf12e8b8d9e36a39af9169c090a24913c'


def sha(f):
    with f.open('rb') as s:
        return file_digest(s, 'sha256').hexdigest()


def prereg_fields():
    lin = load(D/'lineage-verification.json')
    actual = policy_identity(MODEL)
    need(lin['candidate_sha256'] == PINNED_IDENTITY == sha(MODEL/'model.safetensors'), 'candidate model changed')
    need(lin['candidate_policy_identity']==actual and lin['all_train_only'] and lin['new_verified_script_draws']>0,
         'unverified recovery model')
    base = D/'corpus.json'
    need(lin['corpus_sha256']==sha(base), 'previous training corpus drift')
    eps = load(base)['episodes']
    need(not any(e['seed'] in SEEDS for e in eps), 'next cohort overlaps already sampled train cases')
    need(set(SEEDS).issubset(range(4000, 4050)) and len(set(SEEDS))==5, 'not an Isaac train cohort')
    return {'previous_specialist': str(MODEL), 'previous_specialist_model_sha256': PINNED_IDENTITY,
            'previous_specialist_policy': actual, 'previous_training_lineage_sha256': sha(D/'lineage-verification.json'),
            'previous_corpus_sha256': sha(base), 'protocol_sha256': sha(E/'protocol.json'),
            'canonical_horizons_sha256': sha(E/'fixtures/eval_horizons.json'),
            'round01_recovered_tasks_do_not_include': list(PILOT),
            'reserved_full_train_cohort': {t:list(SEEDS) for t in TASKS},
            'authorized_pilot_only': {t:[SEEDS[0]] for t in PILOT},
            'output': str(R/'autonomous'), 'purpose':'true RECAP exploration with previously learned policy; investigate mechanical-task recovery gaps',
            'evaluation_ineligible':True, 'policy_export_or_promotion':False, 'human_control':False,
            'scope':'train only; never use these outcomes in running Round01 screen; larger collection waits for interpretation'}


def init():
    doc = prereg_fields()
    need(not (R/'autonomous').exists(), 'register prior to collection')
    save_new(PLAN,dict(kind='next-recap-policy-train-acquisition-v1',registered_unix_ns=time.time_ns(),
                       code_sha256=sha(Path(__file__)), **doc))
    print('REGISTER_NEXT_POLICY_TRAIN', str(PLAN), sha(PLAN))


def verify():
    m = load(PLAN)
    need(m['code_sha256']==sha(Path(__file__)) and all(m[k]==v for k,v in prereg_fields().items()), 'training acquisition drift')
    return m


def audit(t):
    m=verify()
    need(t in PILOT, 'only registered pilot tasks may run')
    h=load(E/'fixtures/eval_horizons.json')[t]
    seed=SEEDS[0]
    root=Path(m['output'])/'train'/t/f'seed-{seed}'
    f=root/'manifest.json'
    row=load(f)
    need(f.stat().st_mtime_ns>=m['registered_unix_ns'] and row['policy']==m['previous_specialist_policy']
         and row['n_action_steps']==50 and row['success_label_source']=='success_original', 'behavior source mismatch')
    [a]=rollout_records(root,t,seed,h)
    path=R/'receipts'/f'{t}.json'
    save_new(path,dict(kind='audited-train-only-latest-policy-rollout-v1', task=t, seed=seed, split='train',
                       original_success=a['success'], actual_actions=a['row_count'], episode_dir=str(root),
                       manifest_sha256=sha(f), execution_sha256=sha(root/'execution.npz'),
                       terminal_sha256=sha(root/'terminal_observation.npz'), numeric_sha256=a['numeric_sha256'],
                       behavior_policy_sha256=m['previous_specialist_policy']['sha256'],
                       registration_sha256=sha(PLAN), evaluation_ineligible=True))
    print('NEW_POLICY_TRAIN_EPISODE', t, seed, a['success'], a['row_count'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest='op',required=True)
    s.add_parser('register')
    s.add_parser('verify')
    s.add_parser('audit').add_argument('task',choices=PILOT)
    a=p.parse_args()
    if a.op=='register': init()
    elif a.op=='verify':
        verify()
        print('LATEST_POLICY_IDENTITIES_VERIFIED',sha(PLAN))
    else: audit(a.task)
