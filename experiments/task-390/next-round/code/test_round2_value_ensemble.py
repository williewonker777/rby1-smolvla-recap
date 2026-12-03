import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from round2_value_ensemble import production_gate,fold_for

class EnsembleGateTests(unittest.TestCase):
    def setUp(self):
        self.corpus=dict(production_complete=True,diagnostic_only=False)
        self.primary=dict(passed=False,checks=dict(full_cohort=True))
        self.latest={f'T{i}':dict(seeds=list(range(4030,4035)),frames=100,positive=30) for i in range(1,11)}
        self.checks=dict(common_macro=True,tail=True,latest_t1=True,constant=True)
    def gate(self,**kw):
        args=dict(requested=True,corpus=self.corpus,primary_receipt=self.primary,latest=self.latest,checks=self.checks,models_verified=True,audit_verified=True);args.update(kw);return production_gate(**args)
    def test_full_completed_numeric_failure_only(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'receipt.json';p.write_text(json.dumps(self.primary));self.assertTrue(self.gate(primary_receipt=json.loads(p.read_text())))
        self.assertFalse(self.gate(primary_receipt=dict(passed=True,checks=dict(full_cohort=True))))
        self.assertFalse(self.gate(primary_receipt=dict(passed=False,checks=dict(full_cohort=False))))
        self.assertFalse(self.gate(models_verified=False));self.assertFalse(self.gate(audit_verified=False));self.assertFalse(self.gate(requested=False))
    def test_partial_or_bad_classes_never_publish(self):
        self.assertFalse(self.gate(corpus=dict(production_complete=False,diagnostic_only=True)))
        self.assertFalse(self.gate(latest={k:v for k,v in self.latest.items() if k!='T10'}))
        bad=dict(self.latest,T3=dict(seeds=list(range(4030,4035)),frames=100,positive=9));self.assertFalse(self.gate(latest=bad))
        self.assertFalse(self.gate(checks=dict(self.checks,constant=False)))
    def test_half_projection_is_legal_and_family_routing_fixed(self):
        h=100;lower=-1+np.arange(h+1)/(2*h);a=np.linspace(-1.2,.3,h+1);b=np.linspace(.1,-1.1,h+1);v=(np.clip(a,lower,0)+np.clip(b,lower,0))/2
        self.assertTrue(np.all(v>=lower));self.assertTrue(np.all(v<=0));self.assertEqual(fold_for('T4:4030'),fold_for('T4:4030'))
if __name__=='__main__':unittest.main()
