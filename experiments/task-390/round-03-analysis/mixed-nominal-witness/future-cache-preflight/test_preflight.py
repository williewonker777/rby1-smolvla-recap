import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import torch
import preflight as p

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        cls.s=p.source();cls.index=p.nc.load(p.H/'index.json');cls.r=cls.index['receipts'][0]
        cls.e=cls.s['entries'][cls.r['index']]
        cfg=PreTrainedConfig.from_pretrained(str(p.w.PATHS['R5']),local_files_only=True)
        pre=make_pre_post_processors(cfg,pretrained_path=str(p.w.PATHS['R5']),preprocessor_overrides={'device_processor':{'device':'cpu'}})[0]
        cls.batch=p.nc.model_batch(pre,p.nc.raw_batch(cls.s,[cls.e]))
    def test_actual_roundtrip(self):
        fields=p.consume(p.H/'cache',self.r,self.s,self.e,self.batch)
        self.assertEqual(fields['noise'].shape,(1,50,32))
        proof=p.nc.load(p.H/'witness.json')
        self.assertEqual(proof['index_sha256'],p.nc.sha(p.H/'index.json'))
        self.assertEqual(len(proof['records']),3)
        self.assertTrue(all(r['student_stock_loss_error']==0 for r in proof['records']))
    def test_duplicate(self):
        with self.assertRaises(FileExistsError):p.produce(p.H/'cache',self.s,self.e)
    def test_malformed_receipts(self):
        for r in (None,{},dict(self.r,index=True),dict(self.r,extra=1),dict(self.r,arrays_sha256='z'*64)):
            with self.assertRaises(ValueError):p.consume(p.H/'cache',r,self.s,self.e,self.batch)
    def test_wrong_entry(self):
        for key,val in [('frame',1),('producer','R4'),('fallback',True),('index',True)]:
            e=dict(self.e);e[key]=val
            with self.assertRaises(ValueError):p.binding(self.s,e)
    def test_t7_fallback(self):
        e=next(e for e in self.s['entries'] if e['fallback'])
        b=p.binding(self.s,e)
        self.assertEqual(b['producer'],'B0');self.assertNotIn('Advantage:',b['teacher_text'])
    def test_physical_and_prompt_tamper(self):
        b={k:v.clone() for k,v in self.batch.items()};b['action'][0,0,0]+=1
        with self.assertRaises(ValueError):p.consume(p.H/'cache',self.r,self.s,self.e,b)
        b={k:v.clone() for k,v in self.batch.items()};b['observation.language.tokens'].zero_()
        with self.assertRaises(ValueError):p.consume(p.H/'cache',self.r,self.s,self.e,b)
    def test_corrupt_and_rehashed_wrong_binding(self):
        with tempfile.TemporaryDirectory(dir=p.H) as d:
            src=p.H/'cache'/f"row-{self.e['index']:04d}";dst=Path(d)/src.name;shutil.copytree(src,dst)
            meta=p.nc.load(dst/'metadata.json');meta['binding']['teacher_text']='wrong'
            (dst/'metadata.json').write_text(json.dumps(meta))
            with self.assertRaises(ValueError):p.consume(d,self.r,self.s,self.e,self.batch)
            r=dict(self.r,metadata_sha256=p.nc.sha(dst/'metadata.json'))
            with self.assertRaises(ValueError):p.consume(d,r,self.s,self.e,self.batch)
    def test_production_disabled(self):self.assertIs(p.PRODUCTION_ENABLED,False)

if __name__=='__main__':unittest.main()
