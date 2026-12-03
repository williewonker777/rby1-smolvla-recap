"""Malformed synthetic ledgers are unit fixtures, never physical TRAIN evidence."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock
from types import SimpleNamespace

import custody as c


class LedgerTests(unittest.TestCase):
    def fixture(self):
        old=[dict(task=t,seed=4039,family=f"{t}:4039",source="autonomous",success=False,
                  calibration=True,actor_start=0,numeric_sha256="synthetic-prior",
                  episode_index=i,preterminal_actions=300) for i,t in enumerate(c.TASKS)]
        rows=[dict(e,calibration=False) for e in old]
        for t in c.TASKS:
            for s in range(4040,4045):
                rows.append(dict(task=t,seed=s,family=f"{t}:{s}",source="autonomous",success=False,
                                 calibration=True,actor_start=0,numeric_sha256="synthetic-parent",
                                 episode_index=len(rows),preterminal_actions=300))
        row=dict(rows[10],source="scripted_recovery",success=True,calibration=False,
                 actor_start=100,correction_verified=True,numeric_sha256="synthetic-changed",episode_index=len(rows))
        rows.append(row)
        return old,rows,[("T1",4040)]

    def check(self,old,rows,keys):
        return c.verify_ledger(old,rows,range(4040,4045),keys)

    def test_exact_retention_and_changed_counts(self):
        a,b,k=self.fixture()
        r=self.check(a,b,k)
        self.assertEqual((r["prior_retained"],r["latest_parents"],r["changed_branches"],r["total"]),(10,50,1,61))
        b[-1]["success"]=b[-1]["correction_verified"]=False
        r=self.check(a,b,k)
        self.assertEqual((r["actor_positive_branches"],r["value_only_branches"]),(0,1))

    def test_no_drop_relabel_reorder_or_calibration_mutation(self):
        for mutation in ("old-label","old-calibration","old-hash","order","drop-child","extra-child"):
            a,b,k=self.fixture()
            if mutation=="old-label":b[0]["success"]=True
            elif mutation=="old-calibration":b[0]["calibration"]=True
            elif mutation=="old-hash":b[0]["numeric_sha256"]="different"
            elif mutation=="order":
                b[10],b[11]=b[11],b[10]
                for i,e in enumerate(b):e["episode_index"]=i
            elif mutation=="drop-child":b.pop()
            else:b.append(dict(b[-1],episode_index=len(b)))
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):self.check(a,b,k)

    def test_excludes_no_takeover_failure_positive_and_successful_parent(self):
        for mutation in ("zero-cut","false-label","unchanged","successful-parent","wrong-family","wrong-split-seed"):
            a,b,k=self.fixture()
            if mutation=="zero-cut":b[-1]["actor_start"]=0
            elif mutation=="false-label":b[-1]["correction_verified"]=False
            elif mutation=="unchanged":b[-1]["numeric_sha256"]=b[10]["numeric_sha256"]
            elif mutation=="successful-parent":b[10]["success"]=True
            elif mutation=="wrong-family":b[-1]["family"]="T1:4041"
            else:b[-1]["seed"]=9500
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):self.check(a,b,k)

    def test_entire_balanced_population_required(self):
        a,b,k=self.fixture();b.pop(59)
        for i,e in enumerate(b):e["episode_index"]=i
        with self.assertRaises(ValueError):self.check(a,b,k)

    def test_capacity_never_implicitly_grants(self):
        cap=dict(unchanged_global_limit=1000,round03_max_total_from_registered_sources=974,
                 max_per_task_by_registered_new_rows={t:100 for t in c.TASKS})
        report=c.capacity_report(dict(total=1020,counts_per_task={t:102 for t in c.TASKS}),cap)
        self.assertEqual(report["global_excess"],20)
        self.assertEqual(report["per_task_excess"],{t:2 for t in c.TASKS})
        self.assertFalse(report["automatic_enrollment_authorized"])
        with self.assertRaisesRegex(ValueError,"separately supplied"):c.authorize_capacity(None,report,{})
        contract=dict(kind="round04-cumulative-capacity-authorization-v1",bindings={"example":"synthetic"},
                      no_prior_trajectory_deletion=True,all_latest_parents_and_changed_branches=True,
                      max_distinct_changed_branches_per_parent=1,latest_parents_per_task=5,
                      max_train_episodes=1020,max_per_task={t:102 for t in c.TASKS})
        c.authorize_capacity(contract,report,{"example":"synthetic"})
        for patch_value in ({"max_train_episodes":1000},{"bindings":{}},{"no_prior_trajectory_deletion":False},
                            {"max_per_task":{t:101 for t in c.TASKS}}):
            with self.subTest(patch=patch_value),self.assertRaises(ValueError):
                c.authorize_capacity({**contract,**patch_value},report,{"example":"synthetic"})

    def test_registered_native_dispatch_and_unchanged_archived_dispatch(self):
        binding={"synthetic":"fixed route"}
        scope={"behavior_policy":{"synthetic":"R5"},"native_clock_replacement":binding}
        r=SimpleNamespace(clock_t1=SimpleNamespace(KEY=("T1",4040),bindings=Mock(return_value=binding)),
                          audit_physical=Mock(return_value={"native_clock_route":binding}),
                          physical_record=Mock(return_value={"stock":True}))
        result=c.audit_physical_route(r,4,"c","p",{},"T1",4040,scope)
        self.assertEqual(result,{"native_clock_route":binding})
        r.audit_physical.assert_called_once_with("c","p",{},"T1",4040,scope)
        r.physical_record.assert_not_called()
        r.audit_physical.return_value={"stock":True}
        self.assertEqual(c.audit_physical_route(r,4,"c","p",{},"T2",4040,scope),{"stock":True})
        c.audit_physical_route(r,3,"c","p",{},"T3",4035,{"behavior_policy":{"old":"policy"}})
        r.physical_record.assert_called_once_with("c","p",{},"T3",4035,{"old":"policy"})

    def test_route_missing_drift_or_nonnative_leak_fail_closed(self):
        binding={"synthetic":"fixed"}
        r=SimpleNamespace(clock_t1=SimpleNamespace(KEY=("T1",4040),bindings=lambda:binding),
                          audit_physical=Mock(return_value={}),physical_record=Mock())
        for bad in ({},{"native_clock_replacement":{"synthetic":"wrong"}}):
            with self.assertRaises(ValueError):
                c.audit_physical_route(r,4,"c","p",{},"T1",4040,bad)
        r.audit_physical.assert_not_called()
        with self.assertRaisesRegex(ValueError,"missing independent"):
            c.audit_physical_route(r,4,"c","p",{},"T1",4040,{"native_clock_replacement":binding})
        r.audit_physical.return_value={"native_clock_route":binding}
        with self.assertRaisesRegex(ValueError,"another family"):
            c.audit_physical_route(r,4,"c","p",{},"T2",4040,{"native_clock_replacement":binding})
        with self.assertRaisesRegex(ValueError,"archived route"):
            c.audit_physical_route(r,3,"c","p",{},"T3",4035,{"native_clock_replacement":binding})

    def test_frozen_source_drift_stops_before_module_import(self):
        with patch.object(c,"sha",return_value="wrong"),patch.object(c,"module") as mod:
            with self.assertRaisesRegex(ValueError,"verifier changed"):c.lane(4)
            mod.assert_not_called()
        with patch.object(c,"sha",side_effect=[
                "c6844ce9391c5d5f9a694dc76d3cdd577eed00660a6a14453f643dfc24ad6415","wrong"]), \
                patch.object(c,"module") as mod:
            with self.assertRaisesRegex(ValueError,"native route source"):c.lane(4)
            mod.assert_not_called()

    def test_incomplete_future_never_opens_live_data_or_modules(self):
        with tempfile.TemporaryDirectory() as td,patch.object(c,"E",Path(td)), \
                patch.object(c,"load") as load,patch.object(c,"lane") as lane:
            with self.assertRaisesRegex(ValueError,"live data not read"):c.sealed_material(4)
            load.assert_not_called();lane.assert_not_called()


if __name__=="__main__":
    unittest.main()
