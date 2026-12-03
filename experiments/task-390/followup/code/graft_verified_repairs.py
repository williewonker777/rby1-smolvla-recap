"""Build a separate cumulative TRAIN snapshot without changing a screened candidate."""
import argparse
from collections import Counter
from pathlib import Path
from qualify_repair import E, S, load, need, preread, save_new, sha
from build_recap_mixed import read_dataset


def graft(labels):
    need(labels and len(labels) == len(set(labels)), 'choose unique audited labels')
    basepath = E/'round-01/corpus.json'
    doc = load(basepath)
    lineage = load(E/'round-01/lineage-verification.json')
    need(lineage['corpus_sha256'] == sha(basepath), 'round01 base lineage drift')
    audited, no_trigger = {}, []
    all_eps = doc['episodes']
    task_counts = Counter(e['task'] for e in all_eps)
    seen = {(e['family'], e['numeric_sha256']) for e in all_eps}
    added = []
    for label in labels:
        rf, f, code = preread(label)
        task, seed = rf['task'], rf['seed']
        a = S/'audited'/f'{label}.json'
        au = load(a)
        need(au['registration_sha256'] == sha(f) and au['verified_only_for_train']
             and (au['task'], au['seed']) == (task, seed), 'unqualified input')
        child = Path(au['child']).resolve()
        need(child == (Path(rf['output'])/'train'/task/f'seed-{seed}').resolve(), 'child path')
        need(all(sha(child/relative) == checksum for relative, checksum in au['files_sha256'].items()), 'child artifacts changed')
        audited[label] = sha(a)
        if au['cut'] is None:
            need(not au['original_success'], 'unexplained unrepaired success')
            no_trigger.append(label)
            continue
        [p] = [e for e in all_eps if e['family'] == au['family'] and e['source'] == 'autonomous']
        need(p['success'] is False and p['dataset_root'] == str(Path(rf['parent'])/'dataset')
             and (au['family'], au['numeric_sha256']) not in seen, 'not a genuinely new same-family branch')
        m = load(child/'manifest.json')
        [raw] = read_dataset(child/'dataset')
        record = {k: v for k, v in raw.items() if k not in ('states', 'actions')}
        record.update(episode_index=len(all_eps)+len(added), task=task, seed=seed, horizon=m['horizon'],
                      family=au['family'], source='scripted_recovery', success=au['original_success'],
                      actor_start=au['cut'], calibration=False, correction_verified=au['original_success'],
                      dataset_root=str(child/'dataset'), row_start=0, row_count=m['executed_actions'],
                      physical_episode_index=0, preterminal_actions=m['executed_actions'],
                      terminal_path=str(child/'terminal_observation.npz'),
                      terminal_sha256=au['files_sha256']['terminal_observation.npz'],
                      source_episode_id='branch:'+au['files_sha256']['manifest.json'],
                      source_manifest_sha256=au['files_sha256']['manifest.json'],
                      branch_manifest_sha256=au['files_sha256']['manifest.json'],
                      parent_manifest_sha256=rf['parent_manifest_sha256'],
                      parent_execution_sha256=rf['parent_execution_sha256'],
                      video_sha256={k[len('dataset/'):]: v for k, v in sorted(au['files_sha256'].items()) if k.endswith('.mp4')},
                      registered_trial_sha256=sha(f), qualification_sha256=sha(a))
        need(len(record['video_sha256'])==3 and au['numeric_sha256']==record['numeric_sha256']
             and raw['row_count'] == record['row_count'] and record['instruction'] == p['instruction'],
             'training physical row mismatch')
        task_counts[task] += 1
        seen.add((au['family'], au['numeric_sha256']))
        added.append(record)
    need(any(e['correction_verified'] for e in added) and max(task_counts.values())<=100 and len(all_eps)+len(added)<=1000, 'no successful repair or budget exceeded')
    doc['episodes'] = all_eps + added
    doc['followup'] = {'audit_receipts_sha256': audited, 'excluded_no_takeover': no_trigger,
                       'parent_corpus_sha256': sha(basepath), 'selection_eligible': False,
                       'scope': 'selected original TRAIN physical repairs; no new behavior collection or evaluation'}
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('labels', nargs='+')
    a = parser.parse_args()
    out = a.output.resolve()
    need(S.resolve() in out.parents, 'isolated followup output required')
    doc = graft(a.labels)
    save_new(out, doc)
    print('CUMULATIVE_TRAIN_SNAPSHOT', len(doc['episodes']), str(out), sha(out))


if __name__=='__main__':
    main()
