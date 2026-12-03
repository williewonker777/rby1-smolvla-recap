import importlib.util, json
from pathlib import Path
import numpy as np
import pytest

SRC=Path(__file__).with_name('evaluate_iteration.py')
spec=importlib.util.spec_from_file_location('ev',SRC); ev=importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)

def make_policy(root,name):
 p=root/name;p.mkdir();(p/'model.safetensors').write_bytes((name+' weights').encode());(p/'config.json').write_text('{}');return p

def seed_dir(root,n):
 p=root; p.mkdir(parents=True)
 for i in range(1,11):(p/f'T{i}.json').write_text(json.dumps({'task':f'T{i}','seeds':list(range(1000*i,1000*i+n))}))
 return p

def result(root,task,ss,pol,horizon,win=1,receipt=True):
 root.mkdir(parents=True,exist_ok=True); rows=[]
 for i,s in enumerate(ss):
  ok=i<win; steps=3 if ok else horizon; rows.append({'task':task,'seed':s,'success':ok,'steps':steps})
  np.savez(root/f'episode_seed{s}.npz',actions=np.zeros((steps-int(ok),16),np.float32),success=ok)
 (root/'episodes.json').write_text(json.dumps(rows));(root/'summary.json').write_text(json.dumps({'task':task,'episodes':len(ss),'successes':win,'horizon_steps':horizon,'policy_path':pol['path']}))
 if receipt:(root/'receipt.json').write_text(json.dumps({'policy':pol,'task':task,'seeds':ss,'horizon':horizon,'completed':True}))

def test_audit_task_rejects_unreceipted_and_bad_trace(tmp_path):
 p=make_policy(tmp_path,'p'); ss=[1,2]; pol=ev.policy(p); d=tmp_path/'out';result(d,'T1',ss,pol,5,1,False)
 with pytest.raises(ValueError): ev.audit_task(d,'T1',ss,pol,5,True)
 assert ev.audit_task(d,'T1',ss,pol,5,False)==1
 np.savez(d/'episode_seed1.npz',actions=np.zeros((5,16),np.float32),success=True)
 with pytest.raises(ValueError): ev.audit_task(d,'T1',ss,pol,5,False)

def test_screen_and_nomination_are_immutable_and_gate_confirm(tmp_path,monkeypatch):
 # isolated fixture root patches module constants; no simulator is started.
 e=tmp_path/'E'; (e/'fixtures').mkdir(parents=True);(e/'protocol.json').write_text('{}');(e/'fixtures'/'eval_horizons.json').write_text(json.dumps({f'T{i}':5 for i in range(1,11)}))
 sc=seed_dir(e/'seeds'/'screen',4); seed_dir(e/'seeds'/'confirm',20); pub=seed_dir(tmp_path/'public',50)
 monkeypatch.setattr(ev,'ROOT',e); r=e/'round-x'; ev.predeclare(r)
 ca=make_policy(tmp_path,'candidate'); r1=make_policy(tmp_path,'r1');b0=make_policy(tmp_path,'b0'); ev.plan(r,ca,r1,b0,pub)
 with pytest.raises(ValueError): ev.task_command(r,'confirm','candidate','T1')
 plan=ev.getplan(r)
 for name,wins in [('candidate',3),('R1',2),('B0',3)]:
  for t in ev.TASKS: result(r/'screen'/name/t,t,ev.seeds(sc)[t],plan['policies'][name],5,wins)
 rep=ev.verify_screen(r);assert rep['criterion_passed']
 n=ev.nominate(r); assert n['frozen_before_confirmation']
 with pytest.raises(ValueError): ev.nominate(r)
 # fingerprint drift prevents a later replacement from being evaluated.
 (ca/'model.safetensors').write_bytes(b'changed')
 with pytest.raises(ValueError):ev.getplan(r)
