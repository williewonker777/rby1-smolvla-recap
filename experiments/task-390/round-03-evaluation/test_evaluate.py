"""CPU-only synthetic traces, gate adversaries, real canonical source/seed checks."""
from copy import deepcopy
from datetime import datetime,timezone
import json
from pathlib import Path
import shlex
import tempfile
import time
import unittest
from unittest.mock import Mock,patch

import numpy as np
import evaluate as ev
import audit_completion as audit


class GateTests(unittest.TestCase):
    def test_fixed_population_and_disjointness(self):
        self.assertEqual(ev.DEV,tuple(range(9370,9374)))
        self.assertEqual(ev.CONFIRM,tuple(range(9520,9540)))
        self.assertEqual(ev.PUBLIC,tuple(range(100000,100050)))
        self.assertFalse(set(ev.DEV)&set(ev.CONFIRM))
        self.assertFalse(set(ev.DEV)&set(range(9360,9364)))
        self.assertFalse(set(ev.CONFIRM)&set(range(9500,9520)))

    def test_nested_seed_map_not_ignored(self):
        value={'confirmation_seeds':{'T1':[9520,9521]},'rng':{'seed':1000},'updates':9522,'seed_flag':True}
        self.assertEqual(set(ev.seed_values(value)),{9520,9521,1000})

    def test_fresh_actual_registry_and_original_sources(self):
        registry=ev.seed_custody()
        self.assertIn(str(ev.E/'next-round/preregistration.json'),registry)
        self.assertIn(str(ev.E/'round-01/plan.json'),registry)
        sources=ev.canonical_sources()
        self.assertIn(str(ev.P/'vla_lab/scripts/eval_smolvla.py'),sources)
        self.assertIn(str(ev.HORIZONS),sources)
        self.assertGreater(len(sources),30)

    def test_canonical_baseline_trees_are_the_originals(self):
        got=ev.baseline_policies()
        for arm in ('R1','B0'):
            self.assertEqual(got[arm]['model_sha256'],ev.BASELINES[arm][1])
            self.assertEqual(got[arm]['tree_sha256'],ev.BASELINES[arm][2])

    def test_all_confirmation_criteria_and_boundaries(self):
        self.assertTrue(ev.threshold([5.,.01],[0.,-4.99]))
        for r1,b0 in [([4.9,.1],[0.,0.]),([6.,0.],[1.,0.]),([6.,1.],[-.01,0.]),([6.,1.],[0.,-5.])]:
            self.assertFalse(ev.threshold(r1,b0))

    def test_independent_original_bootstrap_exact_and_gate(self):
        c=np.ones((10,20));a=c.copy();b=c.copy()
        a[:,:4]=0
        m={'candidate':c,'R1':a,'B0':b}
        g=audit.independent_gate(m)
        self.assertTrue(g['passed'])
        self.assertEqual(g['candidate_vs_R1_pp'],ev.paired(c,a))
        self.assertEqual(g['candidate_vs_B0_pp'],[0.,0.])
        self.assertFalse(audit.independent_gate(dict(m,R1=c))['passed'])

    def test_short_or_nonbinary_confirmation_cannot_pass(self):
        with self.assertRaisesRegex(ValueError,'200 paired'):
            ev.paired(np.ones((10,4)),np.zeros((10,4)))
        bad=np.ones((10,20));bad[0,0]=np.nan
        with self.assertRaises(ValueError):ev.paired(bad,np.zeros((10,20)))
        with self.assertRaisesRegex(ValueError,'600 paired'):
            audit.independent_gate({'candidate':np.ones((10,20)),'R1':np.zeros((10,20))})

    def test_current_missing_actor_and_completion_are_fail_closed(self):
        if ev.ACTOR_AUDIT.exists():self.skipTest('actor became complete concurrently')
        with self.assertRaisesRegex(ValueError,'no complete actual'):
            ev.actor_lineage()
        with self.assertRaisesRegex(ValueError,'no completed Round03'):
            audit.verify_complete()
        self.assertFalse(ev.PLAN.exists())
        self.assertFalse(ev.REG.exists())

    def test_missing_lineage_before_any_registration_write(self):
        with tempfile.TemporaryDirectory(dir=ev.HERE) as tmp:
            root=Path(tmp)
            with patch.object(ev,'HERE',root),patch.object(ev,'REG',root/'evaluation-contract.json'),patch.object(ev,'PLAN',root/'plan.json'),patch.object(ev,'check',side_effect=ValueError('no trained actor')):
                with self.assertRaisesRegex(ValueError,'no trained actor'):ev.predeclare()
                self.assertEqual(list(root.iterdir()),[])

    def test_existing_partial_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory(dir=ev.HERE) as tmp:
            root=Path(tmp);(root/'development').mkdir()
            with patch.object(ev,'HERE',root),patch.object(ev,'check') as check:
                with self.assertRaisesRegex(ValueError,'refuse existing'):ev.predeclare()
                check.assert_not_called()

    def test_downstream_cannot_launch_from_presence_only(self):
        reg=dict(phases={p:ev.seed_spec(p) for p in ('development','confirmation','public')})
        p=dict(policies={a:{'path':'/fixture/'+a}for a in ev.ARMS})
        with patch.object(ev,'plan',return_value=(reg,p)),patch.object(ev,'audit_development',return_value={'criterion_passed':False}),patch.object(ev.subprocess,'run') as run:
            with self.assertRaisesRegex(ValueError,'development does not pass'):ev.launch('confirmation','candidate','T1')
            run.assert_not_called()
        with patch.object(ev,'plan',return_value=(reg,p)),patch.object(ev,'audit_confirmation',return_value={'passed':False}),patch.object(ev.subprocess,'run') as run:
            with self.assertRaisesRegex(ValueError,'confirmation does not pass'):ev.launch('public','candidate','T1')
            run.assert_not_called()

    def test_command_preserves_original_evaluation_not_teacher(self):
        reg=dict(phases={p:ev.seed_spec(p) for p in ('development','confirmation','public')})
        p=dict(policies={a:{'path':'/fixture/'+a}for a in ev.ARMS})
        c=ev.command('confirmation','R1','T1',reg,p)
        self.assertEqual(c[c.index('--n-action-steps')+1],'50')
        self.assertEqual(c[c.index('--episodes')+1],'20')
        self.assertEqual(c[c.index('--policy-path')+1],'/fixture/R1')
        self.assertIn('--no-video',c)
        self.assertNotIn('teacher',' '.join(c))
        with self.assertRaises(ValueError):ev.command('public','B0','T1',reg,p)


class PhysicalReceiptTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=ev.HERE)
        self.root=Path(self.temp.name)
        self.e=self.root/'e';self.e.mkdir()
        self.round=self.e/'round';self.round.mkdir()
        self.h=self.e/'h.json';ev.write(self.h,{'T1':4})
        self.regpath=self.round/'evaluation-contract.json';ev.write(self.regpath,{'synthetic':True})
        self.patches=[patch.object(ev,'HERE',self.round),patch.object(ev,'E',self.e),patch.object(ev,'HORIZONS',self.h),patch.object(ev,'REG',self.regpath)]
        for p in self.patches:p.start()
        self.pol={'path':'/synthetic/candidate','model_sha256':'a'*64,'tree_sha256':'b'*64}
        self.reg={'created_unix_ns':time.time_ns()-10000000,'phases':{'development':{'seed_dir':'/synthetic/seeds','episodes_per_task':4,'seeds':{'T1':list(ev.DEV)}}}}
        self.plan={'policies':{'candidate':self.pol}}
        self.folder=self.round/'development/candidate/T1';self.folder.mkdir(parents=True)
        self.cmd=ev.command('development','candidate','T1',self.reg,self.plan)
        created=time.time_ns()
        rows=[{'task':'T1','seed':s,'success':False,'steps':4}for s in ev.DEV]
        ev.write(self.folder/'episodes.json',rows)
        ev.write(self.folder/'summary.json',{'task':'T1','episodes':4,'horizon_steps':4,'successes':0,'policy_path':self.pol['path']})
        for seed in ev.DEV:np.savez(self.folder/f'episode_seed{seed}.npz',success=np.array(False),actions=np.zeros((4,16)))
        prefix=self.e/'logs'/ev.label('development','candidate','T1');prefix.parent.mkdir()
        self.mp,self.cp=Path(str(prefix)+'-usage.json'),Path(str(prefix)+'-command.txt')
        ev.write(self.mp,dict(command=self.cmd,started=datetime.now(timezone.utc).isoformat(),exit_code=0,error=None,samples=3,device_peak_mib=9000))
        self.cp.write_text(shlex.join(['sim']+self.cmd)+'\n')
        self.row=dict(kind='round03-evaluation-task-v1',completed=True,phase='development',arm='candidate',task='T1',
                      seeds=list(ev.DEV),policy=self.pol,horizon=4,control=ev.CONTROL,command=self.cmd,
                      contract_sha256=ev.sha(self.regpath),created_unix_ns=created,completed_unix_ns=time.time_ns()+10000000,
                      artifact_tree_sha256=ev.artifacts(self.folder),episodes_sha256=ev.sha(self.folder/'episodes.json'),summary_sha256=ev.sha(self.folder/'summary.json'),
                      meter=dict(path=str(self.mp),sha256=ev.sha(self.mp),command_path=str(self.cp),command_sha256=ev.sha(self.cp)))
        self.save_row()

    def save_row(self):
        (self.folder/'receipt.json').write_text(json.dumps(self.row))

    def tearDown(self):
        for p in reversed(self.patches):p.stop()
        self.temp.cleanup()

    def audited(self):
        return ev.audit_task('development','candidate','T1',self.reg,self.plan)

    def test_complete_actual_shape_fixture(self):
        self.assertEqual(self.audited(),0)

    def test_incomplete_receipt(self):
        self.row['completed']=False;self.save_row()
        with self.assertRaisesRegex(ValueError,'incomplete'):self.audited()

    def test_real_trace_numeric_shape_required(self):
        np.savez(self.folder/f'episode_seed{ev.DEV[0]}.npz',success=np.array(False),actions=np.zeros((3,16)))
        with self.assertRaisesRegex(ValueError,'bad trace'):self.audited()

    def test_meter_command_cannot_be_rebound_by_hash_only(self):
        m=ev.load(self.mp);m['command']=['echo','not simulator'];self.mp.write_text(json.dumps(m))
        self.row['meter']['sha256']=ev.sha(self.mp);self.save_row()
        with self.assertRaisesRegex(ValueError,'exact metered'):self.audited()

    def test_sampled_memory_cap_is_enforced(self):
        m=ev.load(self.mp);m['device_peak_mib']=15001;self.mp.write_text(json.dumps(m))
        self.row['meter']['sha256']=ev.sha(self.mp);self.save_row()
        with self.assertRaisesRegex(ValueError,'exact metered'):self.audited()

    def test_trial_must_follow_registration(self):
        self.reg['created_unix_ns']=self.row['completed_unix_ns']+1
        with self.assertRaisesRegex(ValueError,'exact metered'):self.audited()

    def test_an_existing_partial_is_not_restarted(self):
        with patch.object(ev,'plan',return_value=(self.reg,self.plan)),patch.object(ev.subprocess,'run') as run:
            with self.assertRaisesRegex(ValueError,'refuse prior/partial'):ev.launch('development','candidate','T1')
            run.assert_not_called()



class IndependentFinalTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=ev.HERE)
        self.root=Path(self.temp.name)
        self.patch=[patch.object(ev,'HERE',self.root),patch.object(ev,'PLAN',self.root/'plan.json')]
        for p in self.patch:p.start()
        ev.write(ev.PLAN,{'policies':{'candidate':{'model_sha256':'a'*64}}})
        self.p=ev.load(ev.PLAN)
        self.reg={'phases':{p:ev.seed_spec(p)for p in ('development','confirmation','public')},'lineage':{'synthetic_fixture':True}}
        self.data={}
        for phase,arms,size in [('development',ev.ARMS,4),('confirmation',ev.ARMS,20),('public',('candidate',),50)]:
            m={a:np.ones((10,size))for a in arms}
            if phase!='public':m['R1'][:,:1]=0
            self.data[phase]=(m,{a:int(v.sum())for a,v in m.items()},
                              {f'{phase}/{a}/{t}':'f'*64 for a in arms for t in ev.TASKS})
        dev=dict(kind='round03-development-report-v1',plan_sha256=ev.sha(ev.PLAN),totals=self.data['development'][1],criterion_passed=True,selection_only=True)
        ev.write(self.root/'development-report.json',dev)
        ev.write(self.root/'development-pass.json',ev.development_pass())
        gate=audit.independent_gate(self.data['confirmation'][0])
        self.assertTrue(gate['passed'])
        conf=dict(kind='round03-confirmation-report-v1',plan_sha256=ev.sha(ev.PLAN),
                  candidate_vs_R1_pp=gate['candidate_vs_R1_pp'],candidate_vs_B0_pp=gate['candidate_vs_B0_pp'],passed=True,criteria=ev.RULE)
        ev.write(self.root/'confirmation-report.json',conf)
        ev.write(self.root/'public-ready.json',ev.public_ready())
        ev.write(self.root/'public-audit.json',dict(kind='round03-public-audit-v1',plan_sha256=ev.sha(ev.PLAN),
                 canonical_episodes=500,model_sha256='a'*64,successes=500,no_promotion_claim=True))
        ev.write(self.root/'completion.json',dict(kind='round03-completed-evaluation-v1',plan_sha256=ev.sha(ev.PLAN),
                 public_audit_sha256=ev.sha(self.root/'public-audit.json'),public_successes=500,no_promotion_claim=True))

    def tearDown(self):
        for p in reversed(self.patch):p.stop()
        self.temp.cleanup()

    def result(self):
        with patch.object(ev,'plan',return_value=(self.reg,self.p)),patch.object(audit,'read_phase',side_effect=lambda phase,*args:self.data[phase]):
            return audit.verify_complete()

    def test_complete_counts_and_original_gate_schema(self):
        x=self.result()
        self.assertEqual((x['physical_evaluation_total'],x['development_episodes'],x['official_public_episodes'],x['metered_task_groups']),(1220,120,500,70))
        self.assertEqual(x['confirmation_outcomes_per_policy'],200)
        self.assertTrue(x['complete_evidence'])

    def test_changed_confirmation_report_cannot_make_a_pass(self):
        f=self.root/'confirmation-report.json';d=ev.load(f);d['candidate_vs_R1_pp'][0]=99.;f.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError,'original paired'):self.result()

    def test_missing_readiness_never_fills_itself(self):
        (self.root/'public-ready.json').unlink()
        with self.assertRaisesRegex(ValueError,'incomplete upstream'):self.result()
        self.assertFalse((self.root/'public-ready.json').exists())

    def test_fail_and_complete_conflict_is_not_completion(self):
        ev.write(self.root/'scientific-failure-development.json',{})
        with self.assertRaisesRegex(ValueError,'not completion'):self.result()

if __name__=='__main__':unittest.main()
