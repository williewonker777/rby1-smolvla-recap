import importlib.util, json
from pathlib import Path
import pytest

SRC=Path(__file__).with_name('run_evaluation_pipeline.py')
spec=importlib.util.spec_from_file_location('pipe',SRC); pipe=importlib.util.module_from_spec(spec);spec.loader.exec_module(pipe)

def policy(root,n):
 p=root/n;p.mkdir();(p/'model.safetensors').write_bytes(n.encode());(p/'config.json').write_text('{}');return p

def seeds(root,count,start):
 root.mkdir(parents=True)
 for i in range(1,11):(root/f'T{i}.json').write_text(json.dumps({'task':f'T{i}','seeds':list(range(start,start+count))}))
 return root

def base(tmp,monkeypatch):
 e=tmp/'E';(e/'fixtures').mkdir(parents=True);(e/'protocol.json').write_text('{}');(e/'fixtures'/'eval_horizons.json').write_text(json.dumps({f'T{i}':7 for i in range(1,11)}));seeds(e/'seeds'/'screen',4,9330);seeds(e/'seeds'/'confirm',20,9460)
 monkeypatch.setattr(pipe,'ROOT',e);monkeypatch.setattr(pipe.ev,'ROOT',e)
 r=e/'round-test';pipe.ev.predeclare(r)
 runner=e/'runstage.bash';runner.write_text('#!/bin/bash\n# meter_human_study.py flock -x 8 registration.sha256 evaluation-fixtures.sha256 scene-fixtures.sha256 device_peak_mib<=15000\n');runner.chmod(0o755)
 lin={'fresh_verified_repairs':1,'new_autonomous_episodes':50,'critic_refit_passed':True,'actor_consumed_corrections':1,'all_train_only':True,'same_parent_child_fold':True,'canonical_eval_hashes_pass':True,'fixed_anchor_sha256':'x'}
 c=policy(tmp,'c');lin['candidate_sha256']=pipe.ev.policy(c)['model_sha256'];(r/'lineage-verification.json').write_text(json.dumps(lin))
 return e,r,c,policy(tmp,'r1'),policy(tmp,'b0'),seeds(tmp/'public',50,100000),runner

def test_plan_only_requires_lineage_and_never_calls_runner(tmp_path,monkeypatch):
 e,r,c,r1,b0,pub,runner=base(tmp_path,monkeypatch)
 answer=pipe.execute(r,c,r1,b0,pub,runner,tmp_path,True)
 assert answer['plan_only'] and (r/'plan.json').is_file() and not (r/'screen').exists()
 # immutable public cohort check prevents accidentally changing official reference.
 (pub/'T1.json').write_text(json.dumps({'task':'T1','seeds':list(range(50))}))
 with pytest.raises(RuntimeError): pipe.official_public_seeds(pub)

def test_confirmation_pass_is_hash_bound(tmp_path):
 d=tmp_path/'round';d.mkdir();(d/'nomination.json').write_text(json.dumps({'candidate_sha256':'m','candidate_tree_sha256':'t'}));(d/'confirmation-report.json').write_text('{}')
 bad={'passed':False}
 with pytest.raises(RuntimeError):pipe.write_confirmation_pass(d,bad)
 good={'passed':True,'scores':{'candidate':1},'candidate_vs_R1_pp':[5,1],'candidate_vs_B0_pp':[0,-4],'confirm_tree_sha256':'x'}
 x=pipe.write_confirmation_pass(d,good);assert x['frozen_before_public']
 assert pipe.write_confirmation_pass(d,good)==x
