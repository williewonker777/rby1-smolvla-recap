import copy
from collections import Counter
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import nominal_cache as m


class CacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases=m.eligible_cases()
        cls.schedule=m.make_schedule(cls.cases,m.teacher_binding(),m.sha(m.CORPUS))

    def test_actual_117_case_pool_and_exact_task_balanced_schedule(self):
        self.assertEqual(len(self.cases),117)
        self.assertEqual(self.schedule,m.make_schedule(self.cases,m.teacher_binding(),m.sha(m.CORPUS)))
        m.verify_schedule(self.schedule)
        rows=self.schedule['entries']
        self.assertEqual(len(rows),3000)
        self.assertEqual(Counter(r['task']for r in rows),dict.fromkeys(m.TASKS,300))
        self.assertEqual(len({r['flow_rng_seed']for r in rows}),3000)
        self.assertTrue(all(4000<=r['seed']<=4019 and r['frame']%50==0 for r in rows))
        self.assertTrue(all(r['frame']+50<=self.cases[r['case_index']]['original_preterminal_actions'] for r in rows))

    def test_reject_changed_schedule(self):
        altered=copy.deepcopy(self.schedule);altered['entries'][0]['frame']+=1
        with self.assertRaisesRegex(ValueError,'schedule'):
            m.verify_schedule(altered)

    def test_actual_recorded_parquet_images_and_action_at_grid(self):
        rows=self.schedule['entries'][:2]
        b=m.raw_batch(self.schedule,rows)
        self.assertEqual(b['action'].shape,(2,50,16))
        self.assertFalse(b['action_is_pad'].any())
        self.assertEqual(b['observation.state'].shape,(2,16))
        for view in m.VIEWS:
            self.assertEqual(b[f'observation.images.{view}'].shape[0],2)
        wrong=copy.deepcopy(rows);wrong[0]['frame']+=1
        with self.assertRaisesRegex(ValueError,'schedule'):
            m.raw_batch(self.schedule,wrong)

    def mock_cache(self,folder):
        batch={'action':torch.zeros(2,50,16),'observation.state':torch.zeros(2,16),
               'actions_id_pad':torch.zeros(2,50,dtype=torch.bool),
               'observation.language.tokens':torch.zeros(2,3,dtype=torch.int64)}
        z=torch.zeros(2,50,32);t=torch.tensor([.2,.7]);rows=self.schedule['entries'][:2]
        path=Path(folder)/'step-000000.npz'
        r=m.cache_write(path,self.schedule,rows,batch,z,t,z)
        return path,r,rows,batch

    def test_cache_roundtrip_and_language_only_difference(self):
        with tempfile.TemporaryDirectory(dir=m.HERE) as d,patch.object(m,'validate_prompt'):
            path,r,rows,batch=self.mock_cache(d)
            batch['observation.language.tokens']+=1
            fields=m.cache_load(path,r,self.schedule,rows,batch)
            self.assertEqual(fields['velocity'].shape,(2,50,32))
            self.assertFalse(fields['velocity'].requires_grad)
            with self.assertRaisesRegex(ValueError,'already exists'):
                m.cache_write(path,self.schedule,rows,batch,fields['noise'],fields['time'],fields['velocity'])

    def test_cache_rejects_physical_normalization_or_padding_drift(self):
        with tempfile.TemporaryDirectory(dir=m.HERE) as d,patch.object(m,'validate_prompt'):
            path,r,rows,batch=self.mock_cache(d)
            for key in ['action','observation.state','actions_id_pad']:
                changed={k:v.clone()for k,v in batch.items()};changed[key].reshape(-1)[0]=1
                with self.assertRaisesRegex(ValueError,'physical'):
                    m.cache_load(path,r,self.schedule,rows,changed)

    def test_cache_rejects_corrupted_bytes_or_metadata(self):
        for target in ('arrays','metadata'):
            with self.subTest(target=target),tempfile.TemporaryDirectory(dir=m.HERE) as d,patch.object(m,'validate_prompt'):
                path,r,rows,batch=self.mock_cache(d)
                p=path if target=='arrays' else path.with_suffix('.json')
                with p.open('ab')as f:f.write(b' ')
                with self.assertRaisesRegex(ValueError,'corrupt'):
                    m.cache_load(path,r,self.schedule,rows,batch)

    def test_cache_rejects_other_schedule_or_frame(self):
        with tempfile.TemporaryDirectory(dir=m.HERE) as d,patch.object(m,'validate_prompt'):
            path,r,rows,batch=self.mock_cache(d)
            schedule=copy.deepcopy(self.schedule);schedule['teacher']['policy_identity']='bad'
            with self.assertRaisesRegex(ValueError,'binding'):
                m.cache_load(path,r,schedule,rows,batch)
            with self.assertRaisesRegex(ValueError,'binding'):
                m.cache_load(path,r,self.schedule,self.schedule['entries'][2:4],batch)

    def test_update_pair_and_native_flow_storage_contract(self):
        with tempfile.TemporaryDirectory(dir=m.HERE) as d,patch.object(m,'validate_prompt'):
            path,r,rows,batch=self.mock_cache(d)
            with self.assertRaisesRegex(ValueError,'paired'):
                m.cache_load(path,r,self.schedule,[rows[0],self.schedule['entries'][3]],batch)
            other=Path(d)/'next.npz'
            with self.assertRaisesRegex(ValueError,'dtype'):
                m.cache_write(other,self.schedule,rows,batch,torch.zeros(2,50,32,dtype=torch.float64),
                              torch.tensor([.2,.7]),torch.zeros(2,50,32))

    def test_padding_bridge_preserves_valid_mask(self):
        raw={'action':torch.zeros(2,50,16),'action_is_pad':torch.zeros(2,50,dtype=torch.bool)}
        got=m.model_batch(lambda b:b,raw)
        self.assertTrue(torch.equal(got['actions_id_pad'],raw['action_is_pad']))
        def bad(b):b['actions_id_pad']=torch.ones(2,50,dtype=torch.bool);return b
        with self.assertRaisesRegex(ValueError,'padding'):
            m.model_batch(bad,raw)


if __name__=='__main__':unittest.main()
