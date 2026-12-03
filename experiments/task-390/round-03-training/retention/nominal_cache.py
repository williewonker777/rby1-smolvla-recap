"""Prospective frozen B0 velocity cache, not an actor trainer or rollout launcher."""
import hashlib
from functools import lru_cache
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
N = E / 'next-round'
W = (E / '../../workspaces/task-387-rby1-smolvla-recap').resolve()
P = W / 'lightwheel_rby1_transfer'
B0 = W / 'runs/B0-oracle-25000/checkpoints/025000/pretrained_model'
CORPUS = N / 'corpus.json'
FLOW_HELPER = N / 'diagnostic/nominal-retention'
sys.path[:0] = [str(FLOW_HELPER), str(P / 'vla_lab/scripts')]
from flow_anchor import field, masked_distance, need, CONDITION_FIELDS  # noqa: E402

B0_ID = 'ed7c71790804083b256a053ba0155299effb76a3e8b7c502df9384a5fccbea33'
TASKS = tuple(f'T{i}' for i in range(1, 11))
STEPS, AUX_BATCH, CHUNK, FLOW = 1500, 2, 50, 32
SCHEDULE_SEED, FLOW_SEED_BASE = 18271, 891000
VIEWS = ('front', 'left', 'right')


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def tensor_digest(value):
    x = value.detach().cpu().contiguous()
    header = json.dumps({'dtype': str(x.dtype), 'shape': list(x.shape)}, sort_keys=True).encode()
    return hashlib.sha256(header + x.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def physical_digest(batch, i):
    need(all(isinstance(v, torch.Tensor) for v in batch.values()), 'descriptive metadata in model input')
    return digest({k: tensor_digest(v[i]) for k, v in sorted(batch.items()) if k not in CONDITION_FIELDS})


def verify_files(files):
    need(all(sha(path) == expected for path, expected in files.items()), 'bound source/model changed')


def teacher_binding():
    from collect_recap_rollouts import policy_identity
    identity = policy_identity(B0)
    need(identity['sha256'] == B0_ID, 'not the canonical B0 policy')
    files = {str(p): sha(p) for p in sorted(B0.iterdir()) if p.is_file()}
    files[str(FLOW_HELPER / 'flow_anchor.py')] = sha(FLOW_HELPER / 'flow_anchor.py')
    stock = W / 'lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py'
    files[str(stock)] = sha(stock)
    files[str(Path(__file__))] = sha(Path(__file__))
    return {'policy_identity': B0_ID, 'policy_path': str(B0), 'files': files,
            'prompt_role': 'original task instruction, no advantage indicator',
            'student_prompt_role': 'same instruction plus positive advantage',
            'normalizer_files': {k: v for k, v in files.items() if 'normalizer' in k}}


def eligible_cases():
    """Read full physical provenance; never consult new-policy or official outcomes."""
    from build_recap_mixed import rollout_records
    corpus = load(CORPUS)
    need(corpus['production_complete'] and len(corpus['episodes']) == 874, 'wrong sealed prior corpus')
    cases = []
    for e in corpus['episodes']:
        if not (e['source'] == 'autonomous' and e['success'] is True
                and 4000 <= e['seed'] <= 4019 and e.get('policy_sha256') == B0_ID):
            continue
        p = W / f"datasets/recap_rollouts/D1/train/{e['task']}/seed-{e['seed']}"
        [actual] = rollout_records(p, e['task'], e['seed'], e['horizon'])
        need(actual['success'] is True and actual['policy_sha256'] == B0_ID
             and actual['n_action_steps'] == 50 and actual['numeric_sha256'] == e['numeric_sha256']
             and actual['source_manifest_sha256'] == e['source_manifest_sha256']
             and actual['preterminal_actions'] == e['preterminal_actions'], 'prior/raw physical provenance mismatch')
        frames = list(range(0, actual['preterminal_actions'] - CHUNK + 1, CHUNK))
        need(frames, 'nominal episode has no full original stock-clock chunk')
        videos = sorted((p / 'dataset/videos').rglob('*.mp4'))
        need(len(videos) == 3, 'missing nominal recorded camera stream')
        files = [p / 'manifest.json', p / 'execution.npz', p / 'terminal_observation.npz',
                 p / 'dataset/data/chunk-000/file-000.parquet', *videos]
        cases.append({'task': e['task'], 'seed': e['seed'], 'parent': str(p), 'frames': frames,
                      'instruction': e['instruction'], 'numeric_sha256': e['numeric_sha256'],
                      'global_prior_episode_index': e['episode_index'], 'physical_episode_index': 0,
                      'original_preterminal_actions': e['preterminal_actions'],
                      'input_sha256': {str(f): sha(f) for f in files}})
    need(len(cases) == 117 and {c['task'] for c in cases} == set(TASKS), 'wrong 117-case nominal pool')
    return sorted(cases, key=lambda c: (int(c['task'][1:]), c['seed']))


def make_schedule(cases, binding, corpus_sha256):
    """Exactly 300 entries/task; choose episode then genuine full native-grid chunk."""
    need(len(cases) == 117 and {c['task'] for c in cases} == set(TASKS), 'wrong schedule pool')
    rng = random.Random(SCHEDULE_SEED)
    population = {t: [i for i, c in enumerate(cases) if c['task'] == t] for t in TASKS}
    labels = [t for _ in range(STEPS * AUX_BATCH // len(TASKS)) for t in TASKS]
    rng.shuffle(labels)
    entries = []
    for i, task in enumerate(labels):
        ci = rng.choice(population[task]); c = cases[ci]
        t = rng.choice(c['frames'])
        need(t % CHUNK == 0 and t + CHUNK <= c['original_preterminal_actions'], 'nonphysical/padded grid input')
        entries.append({'index': i, 'update': i // AUX_BATCH, 'slot': i % AUX_BATCH,
                        'case_index': ci, 'task': task, 'seed': c['seed'], 'frame': t,
                        'flow_rng_seed': FLOW_SEED_BASE + i})
    return {'kind': 'prospective-round03-nominal-flow-schedule-v1', 'steps': STEPS, 'aux_batch': AUX_BATCH,
            'coefficient': 0.1, 'sampling': '300/task; uniform original successful episode and full native-grid chunk',
            'chunk_size': CHUNK, 'physical_action_dimensions': 16, 'velocity_dimensions': FLOW,
            'no_padded_frames_sampled': True, 'official_data': False, 'optimizer_updates': 0,
            'corpus_path': str(CORPUS), 'corpus_sha256': corpus_sha256, 'teacher': binding,
            'cases': cases, 'entries': entries, 'schedule_rng_seed': SCHEDULE_SEED}


def verify_schedule(schedule, physical=False):
    expected = make_schedule(schedule['cases'], schedule['teacher'], schedule['corpus_sha256'])
    need(schedule == expected and sha(CORPUS) == schedule['corpus_sha256'], 'changed schedule/corpus')
    need(schedule['teacher'] == teacher_binding(), 'changed teacher/normalization/source')
    if physical:
        need(schedule['cases'] == eligible_cases(), 'changed physical nominal source pool')


def raw_batch(schedule, entries):
    """Original recorded camera frame/state/action from one raw Parquet episode."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    rows = []
    for entry in entries:
        need(entry == schedule['entries'][entry['index']], 'row is not in the frozen schedule')
        c = schedule['cases'][entry['case_index']]
        verify_files(c['input_sha256'])
        p, t = Path(c['parent']), entry['frame']
        need(t % CHUNK == 0 and t + CHUNK <= c['original_preterminal_actions'], 'bad physical stock frame')
        with np.load(p / 'execution.npz', allow_pickle=False) as z:
            state, target = z['states'][t].copy(), z['actions'][t:t+CHUNK].copy()
        ds = LeRobotDataset('local/nominal-flow-retention', root=p / 'dataset', video_backend='pyav')
        row = ds[t]
        need(int(row['frame_index']) == t and int(row['episode_index']) == 0
             and row['task'] == c['instruction'] and np.array_equal(row['observation.state'].numpy(), state)
             and np.array_equal(row['action'].numpy(), target[0]), 'Parquet/image/action alignment changed')
        rows.append({**{k: row[k] for k in ['observation.state', *[f'observation.images.{v}' for v in VIEWS]]},
                     'action': torch.from_numpy(target), 'task': row['task']})
    need(bool(rows), 'empty cache batch')
    result = {k: torch.stack([r[k] for r in rows]) for k in rows[0] if k != 'task'}
    result['task'] = [r['task'] for r in rows]
    result['action_is_pad'] = torch.zeros((len(rows), CHUNK), dtype=torch.bool)
    return result


def model_batch(processor, raw):
    b = processor({k: v.clone() if isinstance(v, torch.Tensor) else list(v) for k, v in raw.items()})
    # Preserve the stock typo-key bridge used by the established main trainer.
    pad = raw['action_is_pad'].to(b['action'].device)
    if 'actions_id_pad' in b:
        need(torch.equal(b['actions_id_pad'], pad), 'preprocessor padding differs')
    b['actions_id_pad'] = pad
    return {k: v for k, v in b.items() if isinstance(v, torch.Tensor)}


@lru_cache(maxsize=1)
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained('HuggingFaceTB/SmolVLM2-500M-Video-Instruct', local_files_only=True)


def validate_prompt(batch, entries, schedule, positive):
    for i, entry in enumerate(entries):
        text = schedule['cases'][entry['case_index']]['instruction']
        if positive:
            text += '\nAdvantage: positive'
        actual = tokenizer().decode(batch['observation.language.tokens'][i].detach().cpu(), skip_special_tokens=True).strip()
        need(actual == text, 'incorrect teacher/student conditioning role')


def draw_flow(policy, entries, device):
    """Actual pinned SmolVLA samplers, isolated CPU RNG; caller restores training RNG."""
    noises, times = [], []
    for entry in entries:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(entry['flow_rng_seed'])
            noises.append(policy.model.sample_noise((1, CHUNK, FLOW), 'cpu'))
            times.append(policy.model.sample_time(1, 'cpu'))
    return torch.cat(noises).to(device), torch.cat(times).to(device)


class FrozenTeacher:
    """Loads only bound B0. Instantiate only in a separately metered CPU/GPU stage."""
    def __init__(self, schedule, device='cpu'):
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        verify_schedule(schedule)
        self.schedule, self.device = schedule, device
        self.policy = SmolVLAPolicy.from_pretrained(str(B0)).to(device).eval()
        self.policy.requires_grad_(False)
        self.processor = make_pre_post_processors(self.policy.config, pretrained_path=str(B0),
                         preprocessor_overrides={'device_processor': {'device': device}})[0]

    def evaluate(self, entries):
        need(not self.policy.training and all(not p.requires_grad for p in self.policy.parameters()), 'teacher is not frozen')
        raw = raw_batch(self.schedule, entries)
        batch = model_batch(self.processor, raw)
        validate_prompt(batch, entries, self.schedule, False)
        noise, time = draw_flow(self.policy, entries, batch['action'].device)
        with torch.no_grad():
            velocity, _, diag = field(self.policy, batch, noise, time)
        need(not velocity.requires_grad, 'teacher gradients leaked')
        prepared = self.policy.prepare_action(batch)
        reconstructed = (noise - prepared - velocity).square()
        error = float((reconstructed - diag['losses_after_forward']).abs().max())
        need(error <= 1e-6, 'not the actual stock loss velocity')
        return batch, noise, time, velocity, error


def validate_entries(schedule, entries):
    need(len(entries) == AUX_BATCH and entries[0]['index'] % AUX_BATCH == 0
         and entries[1]['index'] == entries[0]['index'] + 1
         and all(row == schedule['entries'][row['index']] for row in entries),
         'cache must represent the exact next paired auxiliary update')


def cache_write(path, schedule, entries, batch, noise, time, velocity):
    """Immutable storage; call only with fields returned by FrozenTeacher.evaluate."""
    path = Path(path)
    validate_entries(schedule, entries)
    need(not path.exists() and not path.with_suffix('.json').exists(), 'cache row already exists')
    need(len(entries) == len(noise) == len(time) == len(velocity) == AUX_BATCH, 'cache batch must be two')
    need(velocity.shape == noise.shape == (AUX_BATCH,CHUNK,FLOW) and time.shape == (AUX_BATCH,)
         and noise.dtype == time.dtype == torch.float32 and (time >= .001).all() and (time <= 1).all(), 'bad field shape/time/dtype')
    need(all(torch.isfinite(v).all() for v in (velocity,noise,time)) and not velocity.requires_grad, 'invalid teacher field')
    need(not batch['actions_id_pad'].any(), 'schedule contains padding')
    meta = {'kind': 'nominal-b0-field-cache-v1', 'schedule_sha256': digest(schedule),
            'teacher_binding_sha256': digest(schedule['teacher']), 'entries': entries,
            'physical_inputs_sha256': [physical_digest(batch,i) for i in range(AUX_BATCH)],
            'teacher_prompt_sha256': [digest({k:tensor_digest(batch[k][i]) for k in batch if k in CONDITION_FIELDS}) for i in range(AUX_BATCH)],
            'velocity_original_dtype': str(velocity.dtype), 'storage_dtype': 'float32',
            'field_role': 'frozen B0 original-task velocity, not ground-truth actions', 'teacher_requires_grad': False}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        np.savez(f, noise=noise.detach().cpu().float().numpy(), time=time.detach().cpu().float().numpy(),
                 velocity=velocity.detach().cpu().float().numpy())
    meta['arrays_sha256'] = sha(path)
    with path.with_suffix('.json').open('x') as f:
        json.dump(meta,f,indent=2,sort_keys=True,allow_nan=False); f.write('\n')
    return {'arrays_sha256':sha(path), 'metadata_sha256':sha(path.with_suffix('.json'))}


def cache_load(path, receipt, schedule, entries, student_batch):
    """Require independently sealed receipt + identical non-language student inputs."""
    path=Path(path)
    validate_entries(schedule, entries)
    need(sha(path)==receipt['arrays_sha256'] and sha(path.with_suffix('.json'))==receipt['metadata_sha256'], 'corrupt cache')
    m=load(path.with_suffix('.json'))
    need(m['kind']=='nominal-b0-field-cache-v1' and m['schedule_sha256']==digest(schedule)
         and m['teacher_binding_sha256']==digest(schedule['teacher']) and m['entries']==entries
         and m['teacher_requires_grad'] is False and m['arrays_sha256']==sha(path), 'cache binding mismatch')
    need(m['physical_inputs_sha256']==[physical_digest(student_batch,i)for i in range(AUX_BATCH)], 'student physical inputs differ')
    validate_prompt(student_batch, entries, schedule, True)
    device=student_batch['action'].device
    with np.load(path,allow_pickle=False) as z:
        need(set(z.files)=={'noise','time','velocity'} and all(z[k].dtype==np.float32 and np.isfinite(z[k]).all() for k in z.files), 'bad cache arrays')
        result={k:torch.from_numpy(z[k].copy()).to(device) for k in z.files}
    need(result['noise'].shape==result['velocity'].shape==(AUX_BATCH,CHUNK,FLOW)
         and result['time'].shape==(AUX_BATCH,) and (result['time']>=.001).all() and (result['time']<=1).all(), 'bad cached geometry/time')
    return result


def student_term(policy, batch, fields):
    """Unweighted term. Caller supplies .1 and accounts aux gradients separately."""
    velocity, _, _ = field(policy, batch, fields['noise'], fields['time'])
    return masked_distance(velocity,fields['velocity'],batch['actions_id_pad'],
                           torch.ones(len(velocity),dtype=torch.bool,device=velocity.device))
