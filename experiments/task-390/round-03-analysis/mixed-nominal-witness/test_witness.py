"""Negative tests against frozen TRAIN-only bank and schedule."""
import copy
import unittest
import witness as w

class WitnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s=w.load(w.H/'cases.json')
    def test_deterministic_schedule(self):
        self.assertEqual(w.schedule(self.s['cases']),self.s['entries'])
        w.validate_schedule(self.s['cases'],self.s['entries'])
    def test_off_grid(self):
        entries=copy.deepcopy(self.s['entries']);entries[0]['frame']+=1
        with self.assertRaises(ValueError):w.validate_schedule(self.s['cases'],entries)
    def test_incomplete_horizon(self):
        entries=copy.deepcopy(self.s['entries']);c=self.s['cases'][entries[0]['case_index']]
        entries[0]['frame']=c['original_preterminal_actions']//50*50
        with self.assertRaises(ValueError):w.validate_schedule(self.s['cases'],entries)
    def test_no_fabricated_recent_T7(self):
        entries=copy.deepcopy(self.s['entries'])
        next(e for e in entries if e['fallback'])['fallback']=False
        with self.assertRaises(ValueError):w.validate_schedule(self.s['cases'],entries)
    def test_wrong_producer(self):
        entries=copy.deepcopy(self.s['entries']);entries[0]['producer']='R3'
        with self.assertRaises(ValueError):w.validate_schedule(self.s['cases'],entries)
    def test_family_coverage(self):
        entries=copy.deepcopy(self.s['entries'])
        rows=[e for e in entries if e['task']=='T1' and e['requested_lane']=='recent']
        for key in ('case_index','seed','frame','producer'):rows[1][key]=rows[0][key]
        with self.assertRaises(ValueError):w.validate_schedule(self.s['cases'],entries)
    def test_wrong_prompt_and_physical_view(self):
        import torch
        entry=self.s['entries'][0]
        instruction=self.s['cases'][entry['case_index']]['instruction']
        tokens=w.nc.tokenizer()(instruction,return_tensors='pt')['input_ids']
        batch={'observation.language.tokens':tokens}
        w.nc.validate_prompt(batch,[entry],self.s,False)
        with self.assertRaises(ValueError):w.nc.validate_prompt(batch,[entry],self.s,True)
        physical={'action':torch.zeros(1,50,16)}
        changed={'action':physical['action'].clone()};changed['action'][0,0,0]=1
        with self.assertRaises(ValueError):w.validate_views(changed,physical)
    def test_real_cpu_witnesses(self):
        proof=w.load(w.H/'witness.json')
        self.assertEqual(proof['cases_sha256'],w.sha(w.H/'cases.json'))
        self.assertEqual([r['producer'] for r in proof['records']],['B0','R3','R4'])
        for r in proof['records']:
            self.assertEqual(r['stock_loss_error'],0)
            self.assertEqual(r['physical_digest'],r['r5_physical_digest'])
            instruction=self.s['cases'][r['entry']['case_index']]['instruction']
            self.assertEqual(r['teacher_prompt'],instruction+('' if r['producer']=='B0' else '\nAdvantage: positive'))
            self.assertEqual(r['r5_prompt'],instruction+'\nAdvantage: positive')
    def test_failed_source_and_wrong_parent(self):
        c=self.s['cases'][0];corpus=w.load(w.T/'corpus.json')
        e=next(e for e in corpus['episodes'] if e['episode_index']==c['corpus_episode_index'])
        for key,val in [('success',False),('policy_sha256','wrong'),('source_manifest_sha256','wrong'),('numeric_sha256','wrong')]:
            changed=dict(e);changed[key]=val
            with self.assertRaises(ValueError):w.validate_parent(changed,w.Path(c['parent']),c['producer'])

if __name__=='__main__':unittest.main()
