import json
import unittest
import numpy as np
import leaf


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.x=leaf.load_inputs()

    def history(self):
        # Synthetic live object/TCP values, never a claim about actual 4040 scene.
        h=np.zeros((101,13));h[1:,0]=self.x['actions'][:100,15]>.5
        h[:,3]=np.linspace(0,.2,101);h[:,6]=.5
        h[:,12]=np.linspace(.05,.2,101)
        return h

    def assess(self,h=None,**changes):
        args=dict(states=self.x['states'][:101],camera_times=self.x['camera_times'][:101],
                  actions=self.x['actions'][:100],targets=self.x['simulator_targets'][:100],
                  history=self.history() if h is None else h)
        args.update(changes)
        return leaf.audit_prefix(self.x,**args)

    def test_actual_source_and_synthetic_full_rule(self):
        self.assertIsNotNone(self.assess())
        self.assertEqual(len(self.x['states']),542)

    def test_exact_all_four_arrays(self):
        for key,arr in [('states',self.x['states'][:101]),('camera_times',self.x['camera_times'][:101]),
                        ('actions',self.x['actions'][:100]),('targets',self.x['simulator_targets'][:100])]:
            bad=arr.copy();bad.flat[0]+=.001
            with self.assertRaises(ValueError):self.assess(**{key:bad})

    def test_all_live_stock_conditions_still_required(self):
        for mode in ('lifted','too_far','no_distance_growth','no_retreat','open'):
            h=self.history()
            if mode=='lifted':h[20:,6]+=.04
            if mode=='too_far':h[:,12]+=.5
            if mode=='no_distance_growth':h[:,12]=.1
            if mode=='no_retreat':h[:,3]=0
            if mode=='open':h[:,0]=1
            with self.assertRaises(ValueError):self.assess(h)

    def test_native100_only_and_consumed(self):
        r=leaf.NativeLeaf();h=self.history();calls=[]
        for t in range(101):
            out=r.observe(t,self.x['states'][t],self.x['camera_times'][t],h[t])
            if t<100:
                self.assertIsNone(out)
                a=self.x['actions'][t];target=self.x['simulator_targets'][t]
                flags=tuple(bool(v>.5) for v in a[14:])
                r.selected(t,a,target,flags);r.apply(t,target,flags,lambda v:calls.append(v.copy()))
            else:self.assertIsNotNone(out)
        self.assertEqual(len(calls),100)
        with self.assertRaises(ValueError):r.observe(101,self.x['states'][101],self.x['camera_times'][101],h[-1])

    def test_no_skipped_early_or_late_boundary(self):
        for t in (50,100,101,150):
            with self.assertRaises(ValueError):leaf.NativeLeaf().observe(t,self.x['states'][t],self.x['camera_times'][t],self.history()[0])

    def test_no_expected_data_substituted_for_capture(self):
        r=leaf.NativeLeaf();h=self.history()
        for t in range(100):
            r.observe(t,self.x['states'][t],self.x['camera_times'][t],h[t])
        with self.assertRaises(ValueError):r.observe(100,self.x['states'][100],self.x['camera_times'][100],h[100])

    def test_actual_historical_stock_signature(self):
        records=json.loads((leaf.E/'round-03-repairs/repair-index.json').read_text())['records']
        count=0
        for row in records:
            if row['task']=='T1' and row['actor_positive_eligible']:
                path=leaf.Path(row['child'])/'execution.npz'
                self.assertEqual(leaf.sha(path),row['files_sha256']['execution.npz'])
                with np.load(path,allow_pickle=False) as z:
                    self.assertIsNotNone(leaf.stock_detector(z['diagnostics'][:row['cut']+1]))
                count+=1
        self.assertEqual(count,2)


if __name__=='__main__':unittest.main()
