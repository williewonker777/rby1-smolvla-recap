import copy
import json
from pathlib import Path
import tempfile
import unittest
import adapter as a

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.s=a.load(a.ARCHIVE);cls.w=a.load(a.H/'witness.json')
    def test_deterministic_and_quota(self):
        out=a._make(self.s['cases'],self.s['bindings'])
        self.assertEqual(out['entries'],self.w['entries'])
        self.assertEqual(len(out['entries']),3000)
        for t in a.TASKS:self.assertEqual(sum(e['task']==t for e in out['entries']),300)
        for u in range(1500):
            x,y=out['entries'][2*u:2*u+2]
            self.assertEqual((x['slot'],y['slot']),(0,1));self.assertEqual(x['task'],y['task']);self.assertEqual(x['producer'],'B0')
    def test_fallback_and_missing(self):
        rows=[e for e in self.w['entries'] if e['fallback']]
        self.assertEqual(len(rows),150);self.assertEqual({e['task'] for e in rows},{'T7'})
        self.assertTrue(all('R5' in v for v in self.w['missing_recent_producers'].values()))
    def test_truthful_overflow(self):
        c=self.w['coverage']['T5:old']
        self.assertEqual((c['eligible_frames'],c['sampled_unique'],c['unsampled_frames']),(152,150,2))
        self.assertEqual(sum(v['sampled_unique'] for k,v in self.w['coverage'].items() if k.endswith(':recent') and k!='T7:recent'),282)
    def test_prompt_identity_rng(self):
        for e in self.w['entries']:
            c=self.w['cases'][e['case_index']];b=self.w['bindings'][e['producer']]
            self.assertEqual(e['producer_identity'],b['sha256']);self.assertEqual(e['producer_path'],b['path'])
            self.assertEqual(e['flow_rng_seed'],891000+e['index'])
            self.assertEqual(e['teacher_text'],c['instruction']+('' if e['producer']=='B0' else '\nAdvantage: positive'))
    def test_offclock_and_duplicates(self):
        cs=copy.deepcopy(self.s['cases']);cs[0]['frames'][0]=1
        with self.assertRaises(ValueError):a._make(cs,self.s['bindings'])
        with self.assertRaises(ValueError):a._make(self.s['cases']+[self.s['cases'][0]],self.s['bindings'])
    def test_failed_original_and_wrong_text(self):
        c=copy.deepcopy(self.s['cases'][0]);c['instruction']='wrong'
        with self.assertRaises(ValueError):a.validate_case(c,self.s['bindings'][c['producer']])
        c=copy.deepcopy(self.s['cases'][0]);c['numeric_sha256']='wrong'
        with self.assertRaises(ValueError):a.validate_case(c,self.s['bindings'][c['producer']])
    def test_actual_failed_original_rejected(self):
        corpus=a.load(a.E/'round-03-training/corpus.json')
        failed=next(e for e in corpus['episodes'] if e['source']=='autonomous' and e['success'] is False and 4000<=e['seed']<=4019)
        c=copy.deepcopy(self.s['cases'][0])
        base=Path(c['parent']).parents[1]
        c.update(task=failed['task'],seed=failed['seed'],parent=str(base/failed['task']/f"seed-{failed['seed']}"))
        with self.assertRaises(ValueError):a.validate_case(c,self.s['bindings']['B0'])
    def test_future_incomplete_unsealed_wrong_producer(self):
        # Synthetic envelopes are rejection-only; no synthetic success is admitted.
        base=dict(kind='sealed-r5-train-originals-v1',production_complete=True,split='train',producer='R5',policy=self.s['bindings']['R5'],originals=[])
        with tempfile.TemporaryDirectory(dir=a.H) as tmp:
            p=Path(tmp)/'invalid.json'
            for change in ({},{'production_complete':False},{'split':'test'},{'producer':'R4'}):
                p.write_text(json.dumps(dict(base,**change)))
                with self.assertRaises(ValueError):a.future_r5(p,a.sha(p),self.s['bindings']['R5'])
                with self.assertRaises(ValueError):a.future_r5(p,'0'*64,self.s['bindings']['R5'])
    def test_corpus_unchanged(self):
        self.assertEqual(a.sha(a.E/'round-03-training/corpus.json'),self.w['corpus_sha256'])
        self.assertEqual(self.w['corpus_rows_retained'],947);self.assertIs(self.w['production_enabled'],False)
        self.assertFalse(self.w['r5_loaded'])

if __name__=='__main__':unittest.main()
