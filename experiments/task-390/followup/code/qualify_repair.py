"""Seal/audit one training-only recovery without touching the running policy experiment."""
import argparse
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import re
import time
import numpy as np

from audit_acquisition import audit_policy_run, need, sha
from build_recap_mixed import numeric_hash, read_dataset
from collect_recap_rollouts import validate_observation, validate_saved_dataset

S = Path(__file__).resolve().parents[1]
E = S.parent
SHAPES = {'front': (480, 640), 'left': (640, 480), 'right': (640, 480)}
TRAIN_TASKS = {'T4', 'T5', 'T6'}


def load(file):
    return json.loads(Path(file).read_text())


def save_new(file, doc):
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open('x') as f:
        json.dump(doc, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')


def parents(task, seed):
    need(task in TRAIN_TASKS and type(seed) is int and 4025 <= seed <= 4029, 'not a registered train-only appliance family')
    root = E/'autonomous/train'/task/f'seed-{seed}'
    m = load(root/'manifest.json')
    audit_policy_run(m, parent=True)
    need(m['train_eligible'] is True and m['success_original'] is False and (m['task'], m['seed']) == (task, seed), 'not an original autonomous failure')
    return root, m


def binding(task, seed, code, diagnostic):
    root, m = parents(task, seed)
    baseline = E/'branch-index.json'
    doc = load(baseline)
    need(doc['complete'], 'requires audited completed cumulative round')
    # Assert this is a previously observed training failure; do not use any screen, confirmation or public rolls.
    [r] = [r for r in doc['new_parents'] if (r['task'], r['seed']) == (task, seed)]
    src = root/'execution.npz'; mf = root/'manifest.json'
    need(Path(r['path']).resolve() == root.resolve()
         and r['manifest_sha256'] == sha(mf) and r['execution_sha256'] == sha(src)
         and not r['success_original'], 'parent drift outside the audited train cohort')
    need(code.is_file() and code.resolve().parent == (S/'code').resolve(), 'collector not frozen in followup/code')
    need(diagnostic.is_file() and (S/'train-diagnostics').resolve() in diagnostic.resolve().parents, 'diagnostic not local train-only evidence')
    return {'task': task, 'seed': seed, 'split': 'train', 'horizon': m['horizon'],
            'parent': str(root), 'parent_manifest_sha256': sha(mf), 'parent_execution_sha256': sha(src),
            'baseline_branch_index_sha256': sha(baseline), 'collector_source': str(code),
            'collector_source_sha256': sha(code), 'training_diagnostic': str(diagnostic),
            'training_diagnostic_sha256': sha(diagnostic), 'round01_protocol_sha256': sha(E/'protocol.json')}


def register(label, task, seed, code, diagnostic, helper_files):
    need(bool(re.fullmatch(r'[a-z][a-z0-9-]{0,36}', label)), 'invalid experiment label')
    record = binding(task, seed, code, diagnostic)
    output = S/'repairs'/label
    need(not output.exists(), 'chosen output already exists; no overwrite')
    receipt = S/'registrations'/f'{label}.json'
    need(all(p.is_file() for p in helper_files), 'missing dependency')
    save_new(receipt, dict(kind='train-only-targeted-repair-v1', label=label, **record,
                          auxiliary_sources={str(p.resolve()): sha(p) for p in helper_files},
                          registered_unix_ns=time.time_ns(), output=str(output), trial_count=1,
                          evaluation_use=False, no_reset_rule=True))
    print('REGISTERED_REPAIR', label, task, seed, sha(receipt))


def verify_arrays(m, pm, x, q, first_trigger):
    n = m['executed_actions']
    cut = m.get('prefix_actions')
    stop = n if cut is None else cut
    need((cut is None and not m['success_original']) or (type(cut) is int and 0 < cut < n), 'invalid takeover boundary')
    expected_owners = ([{'start': 0, 'stop': stop, 'owner': 'autonomous_policy'}] +
                       ([{'start': stop, 'stop': n, 'owner': 'scripted_recovery'}] if cut is not None else []))
    need(m['source_controller_segments'] == expected_owners, 'ownership receipt')
    need(m['train_eligible'] == bool(cut is not None and m['success_original']), 'force-positive eligibility')
    need(x['states'].shape == x['actions'].shape == (n, 16)
         and x['simulator_targets'].shape == (n, len(pm['joint_names'])), 'wrong action/target shape')
    need(all(np.isfinite(x[key]).all() for key in ('actions', 'states', 'simulator_targets', 'diagnostics', 'camera_times')), 'nonfinite execution')
    mask = np.arange(n) >= stop
    need(np.array_equal(x['controller'], mask) and x['stages'].shape == (n,), 'controller trace mismatch')
    for key in ('actions', 'simulator_targets'):
        need(np.array_equal(x[key][:stop], q[key][:stop]), 'changed prefix '+key)
    upto = min(stop+1, n)
    err = float(np.abs(x['states'][:upto]-q['states'][:upto]).max())
    need(np.isfinite(err) and err <= .05 and np.isclose(err, m['max_replay_state_error'], atol=1e-7), 'replay state drift')
    idx, proof = first_trigger(x, m['task'], n if cut is None else cut+1)
    need(idx == cut and proof == m.get('failure_proof'), 'not the first actual failure trigger')
    if cut is not None:
        need(not np.array_equal(x['simulator_targets'][cut:], q['simulator_targets'][cut:n]), 'controller did not change actual applied targets')
    return {'cut': cut, 'teacher_actions': 0 if cut is None else n-cut, 'error': err,
            'numeric_sha256': numeric_hash(x['states'], x['actions']),
            'target_signature': hashlib.sha256(x['simulator_targets'].tobytes()+x['actions'].tobytes()).hexdigest()}


def get_detector(source):
    spec = importlib.util.spec_from_file_location(source.stem, source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    check = mod.failure_evidence
    argc = len([v for v in inspect.signature(check).parameters.values()
                if v.kind in (v.POSITIONAL_ONLY, v.POSITIONAL_OR_KEYWORD)])

    def first(x, task, limit):
        hist = x['diagnostics']
        ctx = [json.loads(v) for v in x['fixture_context']] if 'fixture_context' in x else None
        need(hist.shape == (len(x['actions']), 13) and ((argc == 1) or (argc == 3 and ctx is not None and len(ctx) == len(hist))), 'unknown detector contract')
        for i in range(limit):
            proof = check(hist[:i+1]) if argc == 1 else check(hist[:i+1], ctx[:i+1], task)
            if proof is not None:
                return i, proof
        return None, None
    return first


def preread(label):
    receipt = S/'registrations'/f'{label}.json'
    rf = load(receipt)
    task, seed = rf['task'], rf['seed']
    code, diagnostic = map(Path, (rf['collector_source'], rf['training_diagnostic']))
    need(all(rf[k] == v for k, v in binding(task, seed, code, diagnostic).items()), 'post-registration drift')
    need(all(sha(Path(f)) == h for f, h in rf['auxiliary_sources'].items()), 'frozen dependency drift')
    return rf, receipt, code


def audit(label):
    rf, receipt, code = preread(label)
    task, seed = rf['task'], rf['seed']
    parent, pm = parents(task, seed)
    child = Path(rf['output'])/'train'/task/f'seed-{seed}'
    m = load(child/'manifest.json')
    need(not (child/'error.json').exists() and (child/'manifest.json').stat().st_mtime_ns >= rf['registered_unix_ns'], 'incomplete or pre-registration data')
    audit_policy_run(m, parent=False)
    for k in ('task', 'seed', 'horizon', 'scene_sha256', 'policy', 'sources_sha256', 'joint_names',
              'action_names', 'instruction', 'camera_keys', 'physics_dt', 'self_collision'):
        need(pm[k] == m[k], 'changed original '+k)
    need(m.get('action_source') == 'scripted_recovery' and bool(m.get('collector_kind'))
         and Path(m['parent']).resolve() == parent.resolve()
         and m['parent_manifest_sha256'] == rf['parent_manifest_sha256']
         and m['parent_execution_sha256'] == rf['parent_execution_sha256']
         and m['collector_sha256'] == rf['collector_source_sha256']
         and m['no_reset_after_takeover'] is True, 'unbound replay lineage')
    with np.load(child/'execution.npz', allow_pickle=False) as x, np.load(parent/'execution.npz', allow_pickle=False) as q:
        outcome = verify_arrays(m, pm, x, q, get_detector(code))
        validate_saved_dataset(child/'dataset', x['states'], x['actions'], SHAPES)
    with np.load(child/'terminal_observation.npz', allow_pickle=False) as z:
        validate_observation(z['state'], z, SHAPES)
    [physical] = read_dataset(child/'dataset')
    need(physical['numeric_sha256'] == outcome['numeric_sha256']
         and physical['instruction'] == m['instruction'] and physical['row_count'] == m['executed_actions'], 'physical numeric identity')
    out = S/'audited'/f'{label}.json'
    files = {str(f.relative_to(child)): sha(f) for f in sorted(child.rglob('*')) if f.is_file()}
    save_new(out, dict(kind='independent-targeted-repair-audit-v1', label=label, task=task, seed=seed,
                      family=f'{task}:{seed}', parent=str(parent), child=str(child),
                      registration_sha256=sha(receipt), original_success=m['success_original'],
                      source='scripted_recovery', verified_only_for_train=True, audited_unix_ns=time.time_ns(),
                      files_sha256=files, **outcome))
    print('AUDITED_REPAIR', label, m['success_original'], outcome['cut'], outcome['teacher_actions'], sha(out))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    ss = p.add_subparsers(dest='command', required=True)
    reg = ss.add_parser('register')
    reg.add_argument('label')
    reg.add_argument('--task', choices=sorted(TRAIN_TASKS), required=True)
    reg.add_argument('--seed', type=int, required=True)
    reg.add_argument('--source', type=Path, required=True)
    reg.add_argument('--diagnostic', type=Path, required=True)
    reg.add_argument('--dependency', type=Path, action='append', default=[])
    ss.add_parser('audit').add_argument('label')
    ss.add_parser('verify').add_argument('label')
    a = p.parse_args()
    if a.command == 'register':
        register(a.label, a.task, a.seed, a.source.resolve(), a.diagnostic.resolve(), a.dependency)
    elif a.command == 'verify':
        print('VERIFIED_REGISTRATION',a.label,sha(preread(a.label)[1]))
    else:
        audit(a.label)


if __name__ == '__main__':
    main()
