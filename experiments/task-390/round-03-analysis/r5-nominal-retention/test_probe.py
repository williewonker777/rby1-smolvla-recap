import unittest
import numpy as np
import probe

class ProtocolTests(unittest.TestCase):
    def test_exact_historical_cases(self):
        current=probe.c.load(probe.H/'cases.json')
        old=probe.c.load(probe.OLD/'registration.json')
        self.assertEqual(current['cases'][:41],old['cases'])
        self.assertEqual(current['noise_seeds'],[3119,7231])
        self.assertEqual(len(current['cases'][41:]),22)
        self.assertEqual(len({(c['task'],c['seed']) for c in current['cases']}),63)
    def test_windows_and_gripper_threshold(self):
        a=np.zeros((50,16)); b=a.copy(); b[:25,:14]=2; b[:25,14:]=.5
        self.assertEqual(probe.p.measure(a,b,25),[2.,0.])
        b[:25,14:]=.50001
        self.assertEqual(probe.p.measure(a,b,25),[2.,1.])
        np.testing.assert_allclose(probe.p.measure(a,b,50),[np.sqrt(2),.5])
    def test_nonfinite_rejected(self):
        a=np.zeros((50,16)); a[0,0]=np.nan
        with self.assertRaises(ValueError): probe.p.measure(a,np.zeros((50,16)),25)
    def test_short_or_wrong_geometry_rejected(self):
        for shape in [(24,16),(50,15)]:
            with self.assertRaises(ValueError): probe.p.measure(np.zeros(shape),np.zeros((50,16)),25)
    def test_original_action_grids_real_and_successful(self):
        for case in probe.c.load(probe.H/'cases.json')['cases']:
            manifest=probe.c.load(probe.Path(case['parent'])/'manifest.json')
            self.assertTrue(manifest['success_original']); self.assertEqual(manifest['split'],'train')
            self.assertEqual(case['frames'],[0,manifest['executed_actions']//100*50])
            for frame,_,target,_ in probe.p.source(case,False):
                self.assertEqual(target.shape,(50,16)); self.assertEqual(frame%50,0)

class OutputTests(unittest.TestCase):
    def test_recompute_audit(self):
        r=probe.c.load(probe.H/'cases.json')
        self.assertEqual(probe.audit(r),probe.c.load(probe.H/'audit.json'))
    def test_independent_macro_and_pair_count(self):
        r=probe.c.load(probe.H/'cases.json'); audit=probe.c.load(probe.H/'audit.json')
        with np.load(probe.H/'cpu-actions.npz',allow_pickle=False) as outputs:
            self.assertEqual(len(outputs.files),170)
            errors={}
            for case in r['cases']:
                for frame,_,target,_ in probe.p.source(case,False):
                    pred=outputs[probe.p.key('R5',case,frame)]
                    err=np.sqrt(np.mean((pred[:,:25,:14].astype(float)-target[None,:25,:14].astype(float))**2,axis=(1,2)))
                    errors.setdefault((case['split'],case['task']),[]).extend(err)
            for split in audit['task_macro']:
                means=[np.mean(v) for (s,t),v in errors.items() if s==split]
                self.assertAlmostEqual(float(np.mean(means)),audit['task_macro'][split]['R5']['25'][0],places=13)

if __name__=='__main__': unittest.main()
