import json, hashlib
from pathlib import Path
import numpy as np
from iter_recap_drawer_followup import failure_evidence
E=Path('<WORKSPACE_ROOT>/agent-workflow/local/evidence/task-390-recap-iterations')
out=[]
for seed in range(4025,4030):
 p=E/f'autonomous/train/T4/seed-{seed}'
 m=json.loads((p/'manifest.json').read_text())
 row={'seed':seed,'success_original':m['success_original'],'executed_actions':m['executed_actions'],
      'parent_sha256':hashlib.sha256((p/'execution.npz').read_bytes()).hexdigest()}
 r=E/f'repairs/fixture/train/T4/seed-{seed}'
 if r.exists():
  rm=json.loads((r/'manifest.json').read_text());z=np.load(r/'execution.npz')
  n=rm['prefix_actions'] if rm['prefix_actions'] is not None else len(z['states'])
  d=z['diagnostics'][:n];ctx=[json.loads(x) for x in z['fixture_context'][:n]]
  cut=next((t for t in range(len(d)) if failure_evidence(d[:t+1],ctx[:t+1],'T4')),None)
  row.update({'old_trigger':rm['prefix_actions'],'new_offline_trigger':cut,
              'remaining_actions':516-cut if cut is not None else None,
              'progress_max_m':max(c['progress'] for c in ctx),
              'progress_at_trigger_m':ctx[cut]['progress'] if cut is not None else None,
              'official_open_component_in_saved_trace':False,
              'qualification':'numeric trigger only; live exact official-open veto additionally required'})
 else:
  row['new_offline_trigger']='unavailable: successful train parent has no fixture-progress diagnostics'
  row['collector_eligibility']='rejected successful parent'
 out.append(row)
(E/'followup/train-diagnostics/t4_screen.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
