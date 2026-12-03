"""Alternative RECAP specialist that keeps B0's own prompt for the positive class.

Same corpus, value labels, sources and trainer as iter_recap_specialist, except:
- starts from B0 itself (not the "Advantage: positive" anchor);
- expert frames (every oracle demonstration frame and every verified teacher-
  recovery frame) and autonomous frames whose value advantage is above the task
  threshold keep the plain task instruction, exactly B0's training prompt; the
  remaining autonomous frames get "\nAdvantage: negative"; no indicator dropout.
  Forcing demonstrations positive follows the anchor stage's own convention, so the
  deployed prompt sees all of B0's demonstrations plus the good on-policy frames
  and the recoveries, and only bad on-policy behavior moves to the negative prompt;
- deployment keeps the plain prompt ('unconditional' processor, as for B1), so the
  deployed input distribution is B0's.
Motivation: on B0's own successful TRAIN observations the anchor's first-25 arm
RMSE is 0.0515 rad against 0.0217 for B0 itself, i.e. the positive-text start point
already moves away from B0's working behavior before any RECAP data is seen.
"""
import argparse
import copy
import json
import random
import sys
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent
P = E.parents[1] / "workspaces/task-387-rby1-smolvla-recap/lightwheel_rby1_transfer"
sys.path[:0] = [str(E / "code/train-lib"), str(P / "vla_lab/scripts"), str(P / "scripts")]

import iter_recap_specialist as S  # noqa: E402
from train_recap_actor import prepare_checkpoint, sha, RENAME  # noqa: E402

B0_MODEL = "8aff23f21ad59db8bf5d45f67c16357e48cb863a0d350933f8d5832770aa17f3"
SOURCES = ("oracle", "autonomous", "scripted_recovery")
NEGATIVE = "\nAdvantage: negative"


def make_getitem(weights):
    def getitem(self, index):
        import torch
        if not 0 <= index < len(self):
            raise IndexError(index)
        source = random.choices(list(SOURCES), list(weights))[0]
        task = random.choice(sorted(self.pools[source]))
        e = random.choice(self.pools[source][task])
        t = random.randrange(e['actor_start'], e['preterminal_actions'])
        item = dict(self.datasets[e['dataset_root']][e['row_start'] + t])
        if (int(item['episode_index']) != e['physical_episode_index'] or
                int(item['frame_index']) != t or item['task'] != e['instruction']):
            raise ValueError('Physical episode identity mismatch')
        pad = torch.arange(50) + t >= e['preterminal_actions']
        action = item['action'].clone()
        if action.shape != (50, 16) or not torch.isfinite(action).all():
            raise ValueError('Invalid action chunk')
        action[pad] = action[int((~pad).sum()) - 1].clone()
        item['action'], item['action_is_pad'] = action, pad
        flag = int(self.labels[f"labels_{e['episode_index']}"][t])
        if source == 'scripted_recovery' and flag != 1:
            raise ValueError('Correction not positive')
        if source == 'oracle':
            flag = 1
        item['iter_global_episode'] = e['episode_index']
        item['iter_family'] = e['family']
        item['iter_source'] = source
        item['iter_task'] = task
        item['iter_verified'] = int(source == 'scripted_recovery')
        if not flag:
            item['task'] += NEGATIVE
        return item
    return getitem


def run(a):
    import torch
    from lerobot.scripts import lerobot_train
    if a.output.exists() or not 0 < a.warmup < a.steps or a.lr <= 0:
        raise ValueError('Require fresh output and valid budget')
    if sha(a.base / 'model.safetensors') != B0_MODEL:
        raise ValueError('Plain-positive specialist must start from B0')
    obj = S.load(a.corpus)
    report = S.load(a.value_report)
    if not report.get('viable') or report['manifest_sha256'] != sha(a.corpus) or report['labels_sha256'] != sha(a.labels):
        raise ValueError('Require passing freshly hash-bound critic labels')
    from iter_recap_value import fold_for
    if report.get('family_folds') != {e['family']: fold_for(e['family']) for e in obj['episodes']}:
        raise ValueError('Missing or mismatched family-disjoint OOF assignment')
    for e in obj['episodes']:
        if e['source'] == 'scripted_recovery':
            parents = [x for x in obj['episodes'] if x['family'] == e['family'] and x['source'] == 'autonomous']
            if len(parents) != 1 or parents[0]['success'] or e['actor_start'] == 0:
                raise ValueError('Recovery needs failed parent and real suffix')
    labels = S.load_indicators(a.labels, obj['episodes'])
    from transformers import AutoTokenizer
    token_config = next(step['config'] for step in S.load(a.base / 'policy_preprocessor.json')['steps']
                        if step.get('registry_name') == 'tokenizer_processor')
    tokenizer = AutoTokenizer.from_pretrained(token_config['tokenizer_name'], local_files_only=True)
    for instruction in {e['instruction'] for e in obj['episodes']}:
        if len(tokenizer(instruction + NEGATIVE + '\n', truncation=False)['input_ids']) > token_config['max_length']:
            raise ValueError('Negative condition would be truncated')
    S.SpecialistView.__getitem__ = make_getitem(a.weights)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    stock, argv = lerobot_train.make_dataset, sys.argv[:]
    factory, update = lerobot_train.make_pre_post_processors, lerobot_train.update_policy
    consumed, pending = Counter(), Counter()
    by_id = {e['episode_index']: e for e in obj['episodes']}

    class CountedProcessor:
        def __init__(self, processor):
            self.processor = processor

        def __getattr__(self, key):
            return getattr(self.processor, key)

        def __call__(self, batch):
            counts = S.episode_draw_counts(batch, by_id)
            sources = batch.pop('iter_source'); batch.pop('iter_task'); batch.pop('iter_verified')
            pending.clear(); pending.update(counts)
            for source, text in zip(sources, batch['task'], strict=True):
                pending[source] += 1
                pending['negative' if text.endswith(NEGATIVE) else 'positive_plain'] += 1
            return self.processor(batch)

    def counted_factory(*args, **kwargs):
        kwargs.pop('dataset_stats', None)
        for key, step in (('preprocessor_overrides', 'normalizer_processor'),
                          ('postprocessor_overrides', 'unnormalizer_processor')):
            if key in kwargs:
                kwargs[key] = dict(kwargs[key]); kwargs[key].pop(step, None)
        pre, post = factory(*args, **kwargs)
        return CountedProcessor(pre), post

    def counted_update(*args, **kwargs):
        result = update(*args, **kwargs)
        consumed.update(pending); consumed['updates'] += 1
        return result

    lerobot_train.make_pre_post_processors = counted_factory
    lerobot_train.update_policy = counted_update
    torch.cuda.set_per_process_memory_fraction(min(1., 7 * 1024**3 / torch.cuda.get_device_properties(0).total_memory))
    with tempfile.TemporaryDirectory(dir=a.output.parent, prefix='.plain-') as tmp:
        init = Path(tmp) / 'pretrained_model'
        prepare_checkpoint(a.base, init, 'unconditional')

        def make(cfg):
            reference = stock(cfg)
            datasets = {str(a.replay): reference}
            for root in {e['dataset_root'] for e in obj['episodes']}:
                if root not in datasets:
                    child = copy.deepcopy(cfg); child.dataset.root = root; child.dataset.repo_id = 'local/iter-recap'
                    datasets[root] = stock(child)
            return S.SpecialistView(reference, datasets, obj['episodes'], labels)
        lerobot_train.make_dataset = make
        sys.argv = ['lerobot-train', f'--policy.path={init}', '--policy.device=cuda', '--policy.push_to_hub=false',
                    f'--policy.optimizer_lr={a.lr}', f'--policy.scheduler_warmup_steps={a.warmup}',
                    f'--policy.scheduler_decay_steps={a.steps}', '--dataset.repo_id=local/RBY1-T1-T10-RECAP-MIXED',
                    f'--dataset.root={a.replay}', f'--rename_map={json.dumps(RENAME)}', '--batch_size=16',
                    '--num_workers=4', '--seed=1000', '--wandb.enable=false', '--log_freq=25',
                    f'--steps={a.steps}', f'--save_freq={a.steps}', f'--output_dir={a.output}']
        try:
            lerobot_train.main()
        finally:
            lerobot_train.make_dataset, sys.argv = stock, argv
            lerobot_train.make_pre_post_processors = factory
            lerobot_train.update_policy = update
    used = [s for s, w in zip(SOURCES, a.weights) if w > 0]
    if consumed['updates'] != a.steps or min(consumed[s] for s in used) < 1 or any(consumed[s] for s, w in zip(SOURCES, a.weights) if w == 0):
        raise RuntimeError('Optimizer sample count mismatch')
    last = (a.output / 'checkpoints/last').resolve(strict=True)
    if int(last.name) != a.steps:
        raise RuntimeError('Final update missing')
    deploy = a.output / 'deploy'; deploy.mkdir()
    prepare_checkpoint(last / 'pretrained_model', deploy / 'pretrained_model', 'unconditional', copy_files=True)
    model_sha = sha(deploy / 'pretrained_model/model.safetensors')
    if model_sha == B0_MODEL:
        raise RuntimeError('Training did not change weights')
    record = dict(kind='round05-plain-positive-specialist-v1', stage='specialist',
                  optimizer_consumed_counts=dict(consumed), steps=a.steps, batch_size=16, seed=1000, lr=a.lr,
                  warmup=a.warmup, sampling_weights=dict(zip(SOURCES, a.weights)), dropout=0.0,
                  positive_text='plain instruction', negative_text=NEGATIVE.strip(), oracle_forced_positive=True,
                  negative_only_for='autonomous frames below the task advantage threshold',
                  initial_model_sha256=B0_MODEL, model_sha256=model_sha, manifest_sha256=sha(a.corpus),
                  labels_sha256=sha(a.labels), value_report_sha256=sha(a.value_report),
                  torch_reserved_peak_mib=torch.cuda.max_memory_reserved() // 1024**2)
    (a.output / 'actor_run.json').write_text(json.dumps(record, indent=2) + '\n')
    print('PLAIN_POSITIVE_TRAIN_PASS', deploy, json.dumps({s: consumed[s] for s in SOURCES}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('base', 'replay', 'output', 'corpus', 'labels', 'value-report'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--steps', type=int, default=1500)
    p.add_argument('--warmup', type=int, default=100)
    p.add_argument('--lr', type=float, default=8e-6)
    p.add_argument('--weights', type=float, nargs=3, default=(0.70, 0.25, 0.05))
    run(p.parse_args())
