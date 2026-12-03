import json,hashlib
from pathlib import Path
O=Path(__file__).resolve().parent;E=O.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
p=dict(analysis='one deterministic projection of original frozen snapshot; no fitting or tuning',
 transform='Vstar=max(-1+t/(2H),min(0,V_snapshot)); only officialH and causal index, never observed length/outcome for projection',
 labels='actual terminal-aware50-step advantage; epsilon=max(1e-7,latest-autonomous task60th-percentile); verified successful suffix forcing unchanged',
 gates=json.loads((E/'followup/supported-critic/preregistration.json').read_text())['preregistered_success'],
 eligibility='diagnostic only, ineligible for running candidate or any lineage activation',
 stopping='one analysis; no gate changes; stop method iterations if failed',
 sources={str(x):sha(x) for x in [E/'round-01/corpus.json',E/'round-01/value/value-labels.npz',E/'round-01/value/value-report.json',E/'followup/supported-critic/preregistration.json']})
with (O/'preregistration.json').open('x') as f:json.dump(p,f,indent=2)
(O/'preregistration.sha256').write_text(sha(O/'preregistration.json')+'  preregistration.json\n');print(sha(O/'preregistration.json'))
