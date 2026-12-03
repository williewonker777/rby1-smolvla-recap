"""Fixed positive-demo anchor for cumulative RECAP specialization.

Anchor SFT forces successful demonstrations positive (30% condition dropout);
it is NOT the subsequent mixed-data indicator rule.
"""
import argparse
from collections import Counter
from dataclasses import fields
import json
from pathlib import Path
import random
import sys
import tempfile
from collect_recap_rollouts import policy_identity
from recap_actor_data import CanonicalActorView, EpisodeSpan
from train_recap_actor import prepare_checkpoint, sha, RENAME

B0_MODEL = '8aff23f21ad59db8bf5d45f67c16357e48cb863a0d350933f8d5832770aa17f3'
BASE_MANIFEST = 'fd09ad415659f17b31249649a8add0c66f0d96cad21940db9525af936ef24863'

def load(path):
    return json.loads(Path(path).read_text())

class AnchorView:
    """Uniform tasks and within-task canonical demonstration starts."""
    def __init__(self, replay):
        self.replay = replay
        self.pools = {}
        for span, (start, stop) in zip(replay.spans, replay.canonical_episode_ranges):
            if span.source == 'oracle':
                self.pools.setdefault(span.task, []).extend(range(start,stop))
        if set(self.pools) != {f'T{i}' for i in range(1,11)}:
            raise ValueError('Anchor needs all ten demonstration tasks')
        self.tasks = sorted(self.pools)
    def __getattr__(self,key):
        if key.startswith('__'):
            raise AttributeError(key)
        return getattr(self.replay,key)
    def __len__(self):
        return sum(map(len,self.pools.values()))
    def __getitem__(self,index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        task = self.tasks[index % 10]
        row = dict(self.replay[random.choice(self.pools[task])])
        row['iter_source'] = 'oracle'
        if random.random() >= .3:
            row['task'] += '\nAdvantage: positive'
        return row

def run(a):
    import torch
    from lerobot.scripts import lerobot_train
    if a.output.exists() or not 0 < a.warmup < a.steps or a.lr <= 0:
        raise ValueError('Require fresh output and valid budget')
    if sha(a.base/'model.safetensors') != B0_MODEL:
        raise ValueError('Anchor must initialize from frozen B0')
    if sha(a.replay/'recap_manifest.json') != BASE_MANIFEST:
        raise ValueError('Anchor requires frozen original mixed corpus')
    obj = load(a.replay/'recap_manifest.json')
    spans = [EpisodeSpan(**{f.name:e[f.name] for f in fields(EpisodeSpan)}) for e in obj['episodes']]
    counts = Counter(e.task for e in spans if e.source=='oracle')
    if counts != {f'T{i}':50 for i in range(1,11)}:
        raise ValueError('Require 500 canonical oracle demonstrations')
    from transformers import AutoTokenizer
    token_config = next(step['config'] for step in load(a.base/'policy_preprocessor.json')['steps']
                        if step.get('registry_name') == 'tokenizer_processor')
    tokenizer = AutoTokenizer.from_pretrained(token_config['tokenizer_name'], local_files_only=True)
    for instruction in {e['instruction'] for e in obj['episodes']}:
        for indicator in ('positive', 'negative'):
            text = instruction + '\nAdvantage: ' + indicator + '\n'
            if len(tokenizer(text, truncation=False)['input_ids']) > token_config['max_length']:
                raise ValueError('Advantage condition would be truncated')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    stock, argv = lerobot_train.make_dataset, sys.argv[:]
    factory, update = lerobot_train.make_pre_post_processors, lerobot_train.update_policy
    consumed, pending_counts = Counter(), Counter()
    class CountedProcessor:
        def __init__(self, processor):
            self.processor = processor
        def __getattr__(self, key):
            return getattr(self.processor, key)
        def __call__(self, batch):
            sources = batch.pop('iter_source')
            pending_counts.clear()
            for source, text in zip(sources, batch['task']):
                pending_counts[source] += 1
                condition = text.split('Advantage: ')[-1] if '\nAdvantage: ' in text else 'dropout'
                pending_counts[condition] += 1
            return self.processor(batch)
    def counted_factory(*args, **kwargs):
        # Loading stats overrides prevents checkpoint state from being restored.
        kwargs.pop('dataset_stats', None)
        for key, step in (('preprocessor_overrides', 'normalizer_processor'),
                          ('postprocessor_overrides', 'unnormalizer_processor')):
            if key in kwargs:
                kwargs[key] = dict(kwargs[key])
                kwargs[key].pop(step, None)
        pre, post = factory(*args, **kwargs)
        return CountedProcessor(pre), post
    def counted_update(*args, **kwargs):
        result = update(*args, **kwargs)
        consumed.update(pending_counts)
        consumed['updates'] += 1
        return result
    lerobot_train.make_pre_post_processors = counted_factory
    lerobot_train.update_policy = counted_update
    torch.cuda.set_per_process_memory_fraction(min(1.,7*1024**3/torch.cuda.get_device_properties(0).total_memory))
    with tempfile.TemporaryDirectory(dir=a.output.parent, prefix='.iter-anchor-') as tmp:
        init = Path(tmp)/'pretrained_model'
        prepare_checkpoint(a.base, init, 'unconditional')
        def make(cfg):
            replay = CanonicalActorView(stock(cfg), spans, chunk_size=50)
            return AnchorView(replay)
        lerobot_train.make_dataset = make
        sys.argv = ['lerobot-train',f'--policy.path={init}','--policy.device=cuda',
            '--policy.push_to_hub=false',f'--policy.optimizer_lr={a.lr}',
            f'--policy.scheduler_warmup_steps={a.warmup}',f'--policy.scheduler_decay_steps={a.steps}',
            f'--dataset.repo_id={obj["dataset_id"]}',f'--dataset.root={a.replay}',
            f'--rename_map={json.dumps(RENAME)}','--batch_size=16','--num_workers=4',
            '--seed=1000','--wandb.enable=false','--log_freq=25',
            f'--steps={a.steps}',f'--save_freq={a.steps}',f'--output_dir={a.output}']
        try:
            lerobot_train.main()
        finally:
            lerobot_train.make_dataset, sys.argv = stock, argv
            lerobot_train.make_pre_post_processors = factory
            lerobot_train.update_policy = update
    if consumed['updates'] != a.steps or consumed['oracle'] != a.steps*16:
        raise RuntimeError('Anchor optimizer sample count mismatch')
    last = (a.output/'checkpoints/last').resolve(strict=True)
    if int(last.name) != a.steps:
        raise RuntimeError('Final update missing')
    deploy = a.output/'deploy'
    deploy.mkdir()
    prepare_checkpoint(last/'pretrained_model', deploy/'pretrained_model','deploy',copy_files=True)
    model_sha = sha(deploy/'pretrained_model/model.safetensors')
    if model_sha == sha(a.base/'model.safetensors'):
        raise RuntimeError('Training did not change weights')
    record = dict(kind='iter-recap-positive-demo-anchor', stage='anchor',
        optimizer_consumed_counts=dict(consumed), steps=a.steps,batch_size=16,seed=1000,lr=a.lr,
        dropout=.3, initial_model_sha256=sha(a.base/'model.safetensors'),model_sha256=model_sha,
        base_identity=policy_identity(a.base), manifest_sha256=sha(a.replay/'recap_manifest.json'),
        torch_reserved_peak_mib=torch.cuda.max_memory_reserved()//1024**2)
    (a.output/'actor_run.json').write_text(json.dumps(record,indent=2)+'\n')
    print('AUTO_RECOVERY_TRAIN_PASS', deploy, flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('base','replay','output'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--steps',type=int,default=750)
    p.add_argument('--warmup',type=int,default=75)
    p.add_argument('--lr',type=float,default=8e-6)
    run(p.parse_args())
