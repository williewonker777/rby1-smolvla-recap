"""CPU-only native T1 leaf. No registration, launch, cohort gate or teacher fork."""
import ast
import hashlib
import json
from pathlib import Path
import importlib.util
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
E = BASE.parents[1]
LEDGER = BASE.parent/'native-grid-t4-ledger-preflight/action_ledger.py'
STOCK = E/'code/train-lib/iter_recap_repair.py'
PARENT = E/'round-04-acquisition/autonomous/train/T1/seed-4040'

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def need(ok, why):
    if not ok: raise ValueError(why)

def load_inputs():
    pins = {BASE/'proof.json':'37c520e977af696d63b56d748524f36e57836bff4ebd45eae767c77d0488d7b9',
            BASE/'tcp-clock-proof.json':'87bf083387ba598904f2d1c6dc148edc478315e26dbf9481fbc7ddd3425ac070',
            E/'round-04-acquisition/receipts/T1.json':'873c920fae32257e11751ce2e25b6726edffe966c78cebd8995074ae4fc9573c',
            LEDGER:'ecfbed4414f9366d347475a4e3c779ef5f328223412fcbae405c6f93e7f59b8c'}
    # Stock digest is read from the independently bound timing proof, not guessed.
    clock = json.loads((BASE/'tcp-clock-proof.json').read_text())
    pins[STOCK] = clock['source_sha256'][str(STOCK)]
    for path, digest in pins.items(): need(sha(path)==digest, 'source pin changed: '+str(path))
    receipt = json.loads((E/'round-04-acquisition/receipts/T1.json').read_text())
    rows = receipt['episodes']; need(len(rows)==5, 'T1 receipt incomplete')
    row = next(r for r in rows if r['seed']==4040)
    need(row['original_success'] is False and row['split']=='train' and row['task']=='T1', 'wrong failure')
    for name,key in [('execution.npz','execution_sha256'),('manifest.json','manifest_sha256')]:
        need(sha(PARENT/name)==row[key], 'parent source changed')
    m=json.loads((PARENT/'manifest.json').read_text())
    need(m['horizon']==542 and m['fps']==15 and m['n_action_steps']==50, 'original clock changed')
    with np.load(PARENT/'execution.npz',allow_pickle=False) as z: arrays={k:z[k].copy() for k in z.files}
    return arrays


def stock_detector(history):
    # Exact function AST only; importing full collector can import simulator modules.
    need(sha(STOCK)=="63c5015355fb0f0d1ce0e8ceabadc593e01655c8172023f9aef24b0d3826530a", "stock detector changed")
    tree=ast.parse(STOCK.read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='failure_evidence')
    ns={'np':np}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),str(STOCK),'exec'),ns)
    return ns['failure_evidence'](history)


def audit_prefix(expected, *, states, camera_times, actions, targets, history):
    """Independent exact prefix + live stock detector predicate, not completion audit."""
    for key,value,stop in [('states',states,101),('camera_times',camera_times,101),
                           ('actions',actions,100),('simulator_targets',targets,100)]:
        need(np.array_equal(expected[key][:stop],value), 'different exact '+key)
    h=np.asarray(history)
    need(h.shape==(101,13) and np.isfinite(h).all(), 'incomplete measured history')
    # Historical stock observation sees the preceding applied grip command.
    need(np.array_equal(h[1:,0], expected['actions'][:100,15]>.5), 'observed grip chronology differs')
    proof=stock_detector(h)
    need(proof is not None, 'live original object-height/distance/closed-retreat rule absent')
    return proof


class NativeLeaf:
    """One instance per separately authorized attempt; no early/late fallback.

    Caller must preserve existing guards and invoke capture on actual locals.
    Lifecycle authorization and persisted at-most-one attempt remain external.
    """
    def __init__(self):
        self.expected=load_inputs()
        spec=importlib.util.spec_from_file_location('t1_exact_action_ledger',LEDGER)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        self.ledger=module.ExactActionLedger()
        self.states=[];self.times=[];self.history=[]
        self.closed=False

    def observe(self,t,state,camera_times,history_row):
        try:
            need(not self.closed and type(t) is int and t==len(self.states) and t<=100,'leaf consumed or wrong chronology')
            self.states.append(np.asarray(state).copy());self.times.append(np.asarray(camera_times).copy())
            self.history.append(np.asarray(history_row).copy())
            need(np.array_equal(self.states,self.expected['states'][:t+1]) and
                 np.array_equal(self.times,self.expected['camera_times'][:t+1]),'exact observation diverged')
            if t<100: return None
            self.closed=True
            actions,flags,targets=self.ledger.verify_prefix(self.expected['actions'][:100],self.expected['simulator_targets'][:100],100)
            return audit_prefix(self.expected,states=self.states,camera_times=self.times,
                                actions=actions,targets=targets,history=self.history)
        except BaseException:
            self.closed=True
            raise

    def selected(self,t,action,target,flags):
        need(not self.closed and t==len(self.states)-1 and t<100,'selection outside prefix')
        self.ledger.selected(t,action,target,flags)

    def apply(self,t,target,flags,original_guarded_apply):
        need(not self.closed and t==len(self.states)-1 and t<100,'apply outside prefix')
        return self.ledger.apply(t,target,flags,original_guarded_apply)
