"""CPU fixtures only. No actual registration, meter, GPU, teacher or production."""
from contextlib import ExitStack
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import torch
import cache_production as p
import nominal_cache as c


class ProductionTests(unittest.TestCase):
    def setUp(self):
        self.stack=ExitStack()
        self.addCleanup(self.stack.close)
        self.tmp=Path(self.stack.enter_context(tempfile.TemporaryDirectory(dir=c.HERE)))
        self.root=self.tmp/'fixture-production';self.root.mkdir()
        self.stack.enter_context(patch.object(c,'STEPS',2))
        self.stack.enter_context(patch.object(p,'DEFAULT_OUTPUT',self.root))
        self.stack.enter_context(patch.object(p,'COMMAND_PATH',self.tmp/'command.txt'))
        self.stack.enter_context(patch.object(p,'METER_PATH',self.tmp/'usage.json'))
        self.s={'teacher':{'fixture_only':True},'entries':[dict(index=i,update=i//2,slot=i%2)for i in range(4)]}
        p.save(self.root/'schedule.json',self.s)
        self.r={'registered_unix_ns':time.time_ns(),'max_device_peak_mib':15000}
        p.save(self.root/'registration.json',self.r)
        p.COMMAND_PATH.write_text(shlex_join(['train',*p.command(self.root)]))
        self.meter_start=datetime.now(timezone.utc).isoformat()
        started=time.time_ns()
        p.save(self.root/'production-started.json',dict(registered_sha256=c.sha(self.root/'registration.json'),
            command_sha256=c.sha(p.COMMAND_PATH),started_unix_ns=started,device='cuda:0',allocator_cap_bytes=7*1024**3))
        batch={'action':torch.zeros(2,50,16),'observation.state':torch.zeros(2,16),
               'actions_id_pad':torch.zeros(2,50,dtype=torch.bool),
               'observation.language.tokens':torch.zeros(2,3,dtype=torch.long)}
        refs=[]
        for u in range(2):
            begin=time.time_ns();path,rp=p.step_paths(self.root,u);entries=self.s['entries'][2*u:2*u+2]
            receipt=c.cache_write(path,self.s,entries,batch,torch.zeros(2,50,32),torch.tensor([.2,.7]),torch.zeros(2,50,32))
            row=dict(update=u,arrays=str(path.relative_to(self.root)),metadata=str(path.with_suffix('.json').relative_to(self.root)),
                     receipt=receipt,entries_sha256=c.digest(entries),started_unix_ns=begin,completed_unix_ns=time.time_ns(),
                     stock_loss_reconstruction_max_error=0.,teacher_device='cuda:0')
            p.save(rp,row);refs.append({'path':str(rp.relative_to(self.root)),'sha256':c.sha(rp)})
        p.save(self.root/'producer-receipt.json',dict(kind='nominal-cache-producer-finished-v1',
            registration_sha256=c.sha(self.root/'registration.json'),schedule_sha256=c.digest(self.s),count=2,
            auxiliary_rows=4,started_unix_ns=started,completed_unix_ns=time.time_ns(),step_receipts=refs,
            optimizer_updates=0,device='cuda:0'))
        self.usage=dict(command=p.command(self.root),exit_code=0,error=None,samples=20,device_peak_mib=5000,started=self.meter_start)
        p.save(p.METER_PATH,self.usage)

    def test_fixture_complete_independent_audit_and_step_interface(self):
        index=p.inspect_production(self.root,self.r,self.s)
        self.assertEqual(index['count'],2)
        self.assertEqual(index['auxiliary_rows'],4)
        self.assertTrue(index['independently_verified'])
        bundle={'root':self.root,'schedule':self.s,'index':index}
        step=p.step_record(bundle,1)
        self.assertEqual(step['path'],self.root/'arrays/step-000001.npz')
        self.assertEqual(step['entries'],self.s['entries'][2:4])
        self.assertEqual(set(step['receipt']),{'arrays_sha256','metadata_sha256'})
        for bad in (-1,2,1.0):
            with self.assertRaises(ValueError):p.step_record(bundle,bad)

    def test_missing_extra_or_partial_arrays_rejected(self):
        path=self.root/'arrays/step-000001.npz'
        data=path.read_bytes();path.unlink()
        with self.assertRaisesRegex(ValueError,'artifacts'):
            p.inspect_production(self.root,self.r,self.s)
        path.write_bytes(data)
        (self.root/'arrays/unexpected.npz').write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError,'artifacts'):
            p.inspect_production(self.root,self.r,self.s)

    def test_extra_attempt_or_error_marker_rejected(self):
        (self.root/'error.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'root files'):
            p.inspect_production(self.root,self.r,self.s)

    def test_hash_corruption_rejected(self):
        path=self.root/'arrays/step-000000.npz'
        with path.open('ab')as f:f.write(b'bad')
        with self.assertRaisesRegex(ValueError,'receipt/hash'):
            p.inspect_production(self.root,self.r,self.s)

    def test_meter_wrong_command_failure_or_over_cap_rejected(self):
        for key,value in [('command',['wrong']),('exit_code',1),('error','bad'),('samples',0),('device_peak_mib',15001)]:
            with self.subTest(key=key):
                d=dict(self.usage);d[key]=value;p.METER_PATH.write_text(json.dumps(d))
                with self.assertRaisesRegex(ValueError,'meter'):
                    p.inspect_production(self.root,self.r,self.s)
        p.METER_PATH.write_text(json.dumps(self.usage))

    def test_stale_or_reordered_timestamps_rejected(self):
        rp=self.root/'step-receipts/step-000001.json'
        row=c.load(rp);row['started_unix_ns']=0;rp.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError,'order'):
            p.inspect_production(self.root,self.r,self.s)

    def test_no_direct_unmetered_producer_or_resume(self):
        with self.assertRaisesRegex(ValueError,'fresh'):
            p.require_live_meter(self.root,self.r)
        with patch.object(p,'verify_registration',return_value=(self.r,self.s)),patch.object(p,'require_live_meter')as meter:
            with self.assertRaisesRegex(ValueError,'partial'):
                p.produce(self.root)
            meter.assert_not_called()

    def test_finalize_and_reverify_index_no_rewrite(self):
        with patch.object(p,'verify_registration',return_value=(self.r,self.s)):
            p.finalize(self.root)
            b=p.load_complete(self.root)
            self.assertEqual(b['index']['count'],2)
            with self.assertRaisesRegex(ValueError,'already finalized'):
                p.finalize(self.root)
            q=self.root/'cache-index.json';d=c.load(q);d['count']=1;q.write_text(json.dumps(d))
            with self.assertRaisesRegex(ValueError,'index differs'):
                p.load_complete(self.root)


def shlex_join(values):
    import shlex
    return shlex.join(values)+'\n'


if __name__=='__main__':unittest.main()
