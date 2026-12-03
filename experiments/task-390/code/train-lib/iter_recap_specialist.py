"""Fixed positive-demo anchor for cumulative RECAP specialization.

Anchor SFT forces successful demonstrations positive (30% condition dropout);
it is NOT the subsequent mixed-data indicator rule.
"""
import argparse
import copy
import numpy as np
from collections import Counter
import json
from pathlib import Path
import random
import sys
import tempfile
from collect_recap_rollouts import policy_identity
from train_recap_actor import prepare_checkpoint, sha, RENAME

B0_MODEL = '8aff23f21ad59db8bf5d45f67c16357e48cb863a0d350933f8d5832770aa17f3'
BASE_MANIFEST = 'fd09ad415659f17b31249649a8add0c66f0d96cad21940db9525af936ef24863'

def load(path):
    return json.loads(Path(path).read_text())

def load_indicators(path, episodes):
    """Close the ZIP before DataLoader forks; workers own only immutable arrays."""
    labels = {}
    with np.load(path, allow_pickle=False) as archive:
        for episode in episodes:
            key = f"labels_{episode['episode_index']}"
            array = np.array(archive[key], copy=True)
            if array.shape != (episode['preterminal_actions'],) or not np.isin(array, [0, 1]).all():
                raise ValueError('Invalid indicator coverage')
            array.setflags(write=False)
            labels[key] = array
    return labels

def episode_draw_counts(batch, episodes_by_id):
    """Validate removable provenance; counts are draws, not unique frames."""
    ids = batch.pop('iter_global_episode').tolist()
    families = batch.pop('iter_family')
    counts = Counter()
    for global_id, family, source, task, verified in zip(
            ids, families, batch['iter_source'], batch['iter_task'],
            batch['iter_verified'].tolist(), strict=True):
        episode = episodes_by_id.get(global_id)
        if episode is None or (source, task, family) != (
                episode['source'], episode['task'], episode['family']):
            raise ValueError('Optimizer global episode provenance mismatch')
        expected_verified = (source == 'scripted_recovery'
                             and episode.get('correction_verified') is True
                             and episode.get('success') is True)
        if bool(verified) != expected_verified or (source == 'scripted_recovery' and not expected_verified):
            raise ValueError('Optimizer episode verification mismatch')
        counts[f'episode:{global_id}'] += 1
        counts[f'family:{family}'] += 1
        if expected_verified:
            counts[f'verified_episode:{global_id}'] += 1
    return counts

class SpecialistView:
    def __init__(self, reference, datasets, episodes, labels):
        self.reference,self.datasets,self.episodes,self.labels=reference,datasets,episodes,labels
        self.pools={}
        for e in episodes:
            source=e['source']; task=e['task']
            if source == 'scripted_recovery' and not (e.get('correction_verified') is True and e.get('success') is True):
                continue  # Unsuccessful teacher experience is critic-only.
            self.pools.setdefault(source,{}).setdefault(task,[]).append(e)
        if any(set(self.pools.get(s,{}))!={f'T{i}' for i in range(1,11)} for s in ('oracle','autonomous')):
            raise ValueError('Require demo and autonomous coverage in all tasks')
        if not self.pools.get('scripted_recovery'):
            raise ValueError('Verified recovery suffix required')
    def __getattr__(self,key):
        if key.startswith('__'): raise AttributeError(key)
        return getattr(self.reference,key)
    def __len__(self):
        return 160000
    def __getitem__(self,index):
        import torch
        if not 0<=index<len(self): raise IndexError(index)
        source=random.choices(['oracle','autonomous','scripted_recovery'],[.70,.25,.05])[0]
        task=random.choice(sorted(self.pools[source]))
        e=random.choice(self.pools[source][task])
        t=random.randrange(e['actor_start'],e['preterminal_actions'])
        item=dict(self.datasets[e['dataset_root']][e['row_start']+t])
        if (int(item['episode_index'])!=e['physical_episode_index'] or
            int(item['frame_index'])!=t or item['task']!=e['instruction']):
            raise ValueError('Physical episode identity mismatch')
        pad=torch.arange(50)+t>=e['preterminal_actions']
        action=item['action'].clone()
        if action.shape!=(50,16) or not torch.isfinite(action).all():
            raise ValueError('Invalid action chunk')
        action[pad]=action[int((~pad).sum())-1].clone()
        item['action'],item['action_is_pad']=action,pad
        flag=int(self.labels[f"labels_{e['episode_index']}"][t])
        if source=='scripted_recovery' and e.get('correction_verified',e.get('success',True)) and flag!=1: raise ValueError('Correction not positive')
        item['iter_global_episode']=e['episode_index']
        item['iter_family']=e['family']
        item['iter_source']=source
        item['iter_task']=task
        item['iter_verified']=int(source=='scripted_recovery')
        if random.random()>=.3:
            item['task']+='\nAdvantage: '+('positive' if flag else 'negative')
        return item

def run(a):
    import torch
    from lerobot.scripts import lerobot_train
    if a.output.exists() or not 0 < a.warmup < a.steps or a.lr <= 0:
        raise ValueError('Require fresh output and valid budget')
    anchor=load(a.anchor_receipt)
    if anchor.get('stage')!='anchor' or sha(a.base/'model.safetensors')!=anchor['model_sha256']:
        raise ValueError('Require fixed positive-demo anchor')
    obj=load(a.corpus)
    report=load(a.value_report)
    if not report.get('viable') or report['manifest_sha256']!=sha(a.corpus) or report['labels_sha256']!=sha(a.labels):
        raise ValueError('Require passing freshly hash-bound critic labels')
    from iter_recap_value import fold_for
    expected = {e['family']: fold_for(e['family']) for e in obj['episodes']}
    if report.get('family_folds') != expected:
        raise ValueError('Missing or mismatched family-disjoint OOF assignment')
    if len({e['episode_index'] for e in obj['episodes']}) != len(obj['episodes']):
        raise ValueError('Duplicate global episode')
    for e in obj['episodes']:
        if not (0 <= e['seed'] < 4050 and e['family']==f"{e['task']}:{e['seed']}"
                and 0 <= e['actor_start'] < e['preterminal_actions'] <= e['row_count']):
            raise ValueError('Unsafe split, family or actor bounds')
        if e['source']=='scripted_recovery':
            parents=[x for x in obj['episodes'] if x['family']==e['family'] and x['source']=='autonomous']
            if len(parents)!=1 or parents[0]['success'] or e['actor_start']==0:
                raise ValueError('Recovery needs failed parent and real suffix')
    labels = load_indicators(a.labels, obj['episodes'])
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
    episodes_by_id = {e['episode_index']: e for e in obj['episodes']}
    class CountedProcessor:
        def __init__(self, processor):
            self.processor = processor
        def __getattr__(self, key):
            return getattr(self.processor, key)
        def __call__(self, batch):
            provenance_counts = episode_draw_counts(batch, episodes_by_id)
            sources = batch.pop('iter_source')
            tasks = batch.pop('iter_task')
            verified = batch.pop('iter_verified').tolist()
            pending_counts.clear()
            pending_counts.update(provenance_counts)
            for source, task, good, text in zip(sources, tasks, verified, batch['task'], strict=True):
                if (source=='scripted_recovery') != bool(good):
                    raise ValueError('Unverified script reached optimizer')
                pending_counts['task:'+task] += 1
                if good:
                    pending_counts['verified_script'] += 1
                    pending_counts['verified_script_dropout' if '\nAdvantage: ' not in text else 'verified_script_positive'] += 1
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
            reference=stock(cfg)
            datasets={str(a.replay):reference}
            for root in {e['dataset_root'] for e in obj['episodes']}:
                if root not in datasets:
                    child=copy.deepcopy(cfg)
                    child.dataset.root=root
                    child.dataset.repo_id='local/iter-recap'
                    datasets[root]=stock(child)
            return SpecialistView(reference,datasets,obj['episodes'],labels)
        lerobot_train.make_dataset = make
        sys.argv = ['lerobot-train',f'--policy.path={init}','--policy.device=cuda',
            '--policy.push_to_hub=false',f'--policy.optimizer_lr={a.lr}',
            f'--policy.scheduler_warmup_steps={a.warmup}',f'--policy.scheduler_decay_steps={a.steps}',
            '--dataset.repo_id=local/RBY1-T1-T10-RECAP-MIXED',f'--dataset.root={a.replay}',
            f'--rename_map={json.dumps(RENAME)}','--batch_size=16','--num_workers=4',
            '--seed=1000','--wandb.enable=false','--log_freq=25',
            f'--steps={a.steps}',f'--save_freq={a.steps}',f'--output_dir={a.output}']
        try:
            lerobot_train.main()
        finally:
            lerobot_train.make_dataset, sys.argv = stock, argv
            lerobot_train.make_pre_post_processors = factory
            lerobot_train.update_policy = update
    if consumed['updates'] != a.steps or min(consumed['oracle'],consumed['autonomous'],consumed['scripted_recovery']) < 1:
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
    record = dict(kind='iter-recap-fresh-value-specialist', stage='specialist',
        optimizer_consumed_counts=dict(consumed), steps=a.steps,batch_size=16,seed=1000,lr=a.lr,
        dropout=.3, initial_model_sha256=sha(a.base/'model.safetensors'),model_sha256=model_sha,
        base_identity=policy_identity(a.base), manifest_sha256=sha(a.corpus), labels_sha256=sha(a.labels), value_report_sha256=sha(a.value_report),
        torch_reserved_peak_mib=torch.cuda.max_memory_reserved()//1024**2)
    (a.output/'actor_run.json').write_text(json.dumps(record,indent=2)+'\n')
    print('AUTO_RECOVERY_TRAIN_PASS', deploy, flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('base','replay','output','corpus','labels','value-report','anchor-receipt'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--steps',type=int,default=1500)
    p.add_argument('--warmup',type=int,default=100)
    p.add_argument('--lr',type=float,default=8e-6)
    run(p.parse_args())
