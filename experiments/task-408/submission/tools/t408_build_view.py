"""TASK-408 zero-copy LeRobot v3 VIEW builder (no video re-encode).

usage: python t408_build_view.py OUT_ROOT REPO_ID SRC_ROOT[:ep,ep,...|:all] [SRC_ROOT[:...] ...]

Selected episodes from several v3 datasets become one dataset:
  * data: one parquet with the selected rows, episode_index / index re-numbered, task_index re-mapped by instruction
  * videos: per camera, every referenced source mp4 gets a new file index (symlink); episode from/to timestamps unchanged
  * meta/episodes: per-episode rows (stats/* columns copied), data/meta file indices 0
  * meta/stats.json: lerobot aggregate_stats over the selected episodes' stored per-episode stats
Audits (fail = exit 1): feature equality; totals; every episode's first+last frame decodes on every camera; sampled frames,
actions and states bit-identical to the source; action/state mean/std vs direct recomputation from the data rows.
"""
import json, sys, shutil
from pathlib import Path
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq

out, repo_id, specs = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
assert not out.exists(), f"{out} exists"
sources = []
for s in specs:
    root, _, sel = s.partition(':')
    root = Path(root)
    info = json.load(open(root / 'meta/info.json'))
    ep = pa.concat_tables([pq.read_table(f) for f in sorted((root / 'meta/episodes').rglob('*.parquet'))]).sort_by('episode_index').to_pylist()
    eps = list(range(len(ep))) if sel in ('', 'all') else [int(x) for x in sel.split(',')]
    assert len(ep) == info['total_episodes'], (root, len(ep), info['total_episodes'])
    sources.append({'root': root, 'info': info, 'ep': ep, 'eps': eps})

# ---- feature compatibility -------------------------------------------------------------------------------------------
def fsig(f):
    d = {'dtype': f['dtype'], 'shape': list(f['shape'])}
    if f['dtype'] == 'video':
        d.update({k: f.get('info', {}).get(k) for k in ('video.codec', 'video.pix_fmt', 'video.height', 'video.width', 'video.fps')})
    return d
base = sources[0]['info']
for s in sources[1:]:
    assert s['info']['fps'] == base['fps'], 'fps differs'
    assert set(s['info']['features']) == set(base['features']), ('feature keys differ', s['root'])
    for k in base['features']:
        assert fsig(s['info']['features'][k]) == fsig(base['features'][k]), ('feature differs', k, s['root'])
video_keys = [k for k, f in base['features'].items() if f['dtype'] == 'video']

# ---- tasks -------------------------------------------------------------------------------------------------------------
instr = []
for s in sources:
    for e in s['eps']:
        t = s['ep'][e]['tasks'][0]
        if t not in instr:
            instr.append(t)
task_index = {t: i for i, t in enumerate(instr)}

# ---- videos: symlink every referenced file under a new index --------------------------------------------------------
(out / 'meta/episodes/chunk-000').mkdir(parents=True)
(out / 'data/chunk-000').mkdir(parents=True)
vmap = {}
for k in video_keys:
    (out / f'videos/{k}/chunk-000').mkdir(parents=True)
    n = 0
    for si, s in enumerate(sources):
        for e in s['eps']:
            r = s['ep'][e]
            key = (si, k, r[f'videos/{k}/chunk_index'], r[f'videos/{k}/file_index'])
            if key not in vmap:
                src = (s['root'] / s['info']['video_path'].format(video_key=k, chunk_index=key[2], file_index=key[3])).resolve(strict=True)
                (out / f'videos/{k}/chunk-000/file-{n:03d}.mp4').symlink_to(src)
                vmap[key] = n; n += 1

# ---- data rows + episodes meta -------------------------------------------------------------------------------------------
frames, rows_meta, start = [], [], 0
for si, s in enumerate(sources):
    df = pd.concat([pd.read_parquet(p) for p in sorted((s['root'] / 'data').rglob('*.parquet'))]).sort_values('index')
    for e in s['eps']:
        r = dict(s['ep'][e])
        part = df[df.episode_index == e].sort_values('frame_index').copy()
        assert len(part) == r['length'] and int(part['index'].iloc[0]) == r['dataset_from_index'], ('rows', s['root'], e)
        new_e = len(rows_meta)
        part['episode_index'] = new_e
        part['index'] = np.arange(start, start + len(part), dtype=part['index'].dtype)
        part['task_index'] = task_index[r['tasks'][0]]
        frames.append(part)
        r['episode_index'] = new_e
        r['data/chunk_index'] = 0; r['data/file_index'] = 0
        r['meta/episodes/chunk_index'] = 0; r['meta/episodes/file_index'] = 0
        r['dataset_from_index'] = start; r['dataset_to_index'] = start + len(part)
        for k in video_keys:
            r[f'videos/{k}/file_index'] = vmap[(si, k, s['ep'][e][f'videos/{k}/chunk_index'], s['ep'][e][f'videos/{k}/file_index'])]
            r[f'videos/{k}/chunk_index'] = 0
        r['_src'] = (si, e)
        rows_meta.append(r); start += len(part)
data = pd.concat(frames, ignore_index=True)
data.to_parquet(out / 'data/chunk-000/file-000.parquet', index=False)
src_of = [r.pop('_src') for r in rows_meta]
schema = pq.read_schema(sorted((sources[0]['root'] / 'meta/episodes').rglob('*.parquet'))[0])
pq.write_table(pa.Table.from_pylist(rows_meta, schema=schema), out / 'meta/episodes/chunk-000/file-000.parquet')
pd.DataFrame({'task_index': list(range(len(instr)))}, index=pd.Index(instr, name='task')).to_parquet(out / 'meta/tasks.parquet')

# ---- stats: aggregate stored per-episode stats (same path delete_episodes uses) ---------------------------------------
from lerobot.datasets.compute_stats import aggregate_stats
from lerobot.datasets.utils import write_stats
per_ep = []
for r in rows_meta:
    st = {}
    for c, v in r.items():
        if not c.startswith('stats/'):
            continue
        _, feat, stat = c.split('/', 2)
        arr = np.array(v)
        if feat in video_keys and stat != 'count':
            arr = np.array(v, dtype=np.float64).reshape(3, 1, 1)
        st.setdefault(feat, {})[stat] = arr
    per_ep.append(st)
write_stats(aggregate_stats(per_ep), out)

info = json.loads(json.dumps(base))
info.update(total_episodes=len(rows_meta), total_frames=int(start), total_tasks=len(instr), splits={'train': f'0:{len(rows_meta)}'})
json.dump(info, open(out / 'meta/info.json', 'w'), indent=4)

# ---- audits ----------------------------------------------------------------------------------------------------------------
from lerobot.datasets.lerobot_dataset import LeRobotDataset
v = LeRobotDataset(repo_id, root=out)
assert v.meta.total_episodes == len(rows_meta) and len(v) == start
srcds = [LeRobotDataset('local/src%d' % i, root=s['root']) for i, s in enumerate(sources)]
ve, worst, ndec = v.meta.episodes, 0.0, 0
for j in range(len(rows_meta)):
    a0, a1 = int(ve[j]['dataset_from_index']), int(ve[j]['dataset_to_index']) - 1
    si, e = src_of[j]
    s0 = int(sources[si]['ep'][e]['dataset_from_index'])
    for off in (0, a1 - a0):
        x = v[a0 + off]; ndec += 1
        if j % 20 == 0 or off == 0 and j < 3:
            y = srcds[si][s0 + off]
            for k in video_keys:
                worst = max(worst, float((x[k] - y[k]).abs().max()))
            assert np.array_equal(x['action'].numpy(), y['action'].numpy()) and np.array_equal(x['observation.state'].numpy(), y['observation.state'].numpy())
            assert x['task'] == y['task']
assert worst == 0.0, f'pixel mismatch {worst}'
chk = {}
for feat in ('action', 'observation.state'):
    a = np.stack(data[feat].to_numpy()).astype(np.float64)
    for stat, ref in (('mean', a.mean(0)), ('std', a.std(0))):
        d = float(np.max(np.abs(np.asarray(v.meta.stats[feat][stat], np.float64).reshape(-1) - ref)))
        chk[f'{feat}.{stat}'] = d
        assert d < 1e-4 * max(1.0, float(np.max(np.abs(ref)))), (feat, stat, d)
per_task = pd.Series([r['tasks'][0] for r in rows_meta]).value_counts().to_dict()
print(json.dumps({'out': str(out), 'episodes': len(rows_meta), 'frames': int(start), 'tasks': len(instr), 'video_files': len(vmap),
                  'first_last_decoded': ndec, 'pixel_max_diff_sampled': worst, 'stats_vs_recomputed_max_abs': chk,
                  'per_task': per_task}, ensure_ascii=False))
