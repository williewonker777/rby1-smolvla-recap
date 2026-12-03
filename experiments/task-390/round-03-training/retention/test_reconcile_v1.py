"""Read-only real audit and exact-case negative checks; never finalize real data."""
import copy
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cache_production as cp
import nominal_cache as c
import reconcile_v1 as r


class ReconciliationTests(unittest.TestCase):
    def test_accepts_only_original_exact_three_receipt_cases(self):
        for want in r.EXACT_EXCEPTIONS.values():
            row={'update':want['update'],'completed_unix_ns':want['completed_unix_ns']}
            self.assertEqual(r.verify_exact_receipt_timestamp(row,want['receipt_mtime_ns'],want['receipt_sha256']),want)

    def test_unknown_even_one_nanosecond_discrepancy_rejected(self):
        with self.assertRaisesRegex(ValueError,'unexpected additional'):
            r.verify_exact_receipt_timestamp({'update':800,'completed_unix_ns':101},100,'0'*64)
        self.assertIsNone(r.verify_exact_receipt_timestamp({'update':800,'completed_unix_ns':100},100,'0'*64))

    def test_known_ids_with_changed_time_digest_or_disappeared_discrepancy_rejected(self):
        want=r.EXACT_EXCEPTIONS[799]
        for which in ('completed','mtime','digest','disappeared'):
            with self.subTest(which=which):
                row={'update':799,'completed_unix_ns':want['completed_unix_ns']}
                mtime=want['receipt_mtime_ns'];sha=want['receipt_sha256']
                if which=='completed':row['completed_unix_ns']+=1
                if which=='mtime':mtime+=1
                if which=='digest':sha='f'*64
                if which=='disappeared':mtime=row['completed_unix_ns']
                with self.assertRaisesRegex(ValueError,'known exception bytes'):
                    r.verify_exact_receipt_timestamp(row,mtime,sha)

    def test_subthreshold_but_unregistered_delta_is_not_accepted(self):
        want=r.EXACT_EXCEPTIONS[850]
        with self.assertRaisesRegex(ValueError,'no broad clock tolerance'):
            r.verify_exact_receipt_timestamp({'update':850,'completed_unix_ns':want['completed_unix_ns']},
                                            want['completed_unix_ns']-99999,want['receipt_sha256'])

    def test_original_run_or_independent_witness_hash_change_rejected(self):
        real_sha=c.sha
        for target in (cp.DEFAULT_OUTPUT/'registration.json',cp.METER_PATH,r.WITNESS):
            with self.subTest(path=target),patch.object(c,'sha',side_effect=lambda p: '0'*64 if Path(p)==target else real_sha(p)):
                with self.assertRaises(ValueError):r.verify_pins(cp.DEFAULT_OUTPUT)

    def test_all_real_1500_pairs_and_4500_artifacts_are_read_only(self):
        root=cp.DEFAULT_OUTPUT
        def snapshot():
            return {str(p.relative_to(root)):(p.stat().st_mtime_ns,p.stat().st_size,c.sha(p))
                    for p in root.rglob('*') if p.is_file()}
        before=snapshot()
        with patch.object(cp,'save',side_effect=AssertionError('read-only audit must not write')):
            bundle=r.audit(root)
        self.assertEqual(before,snapshot())
        index=bundle['index']
        self.assertEqual(index['count'],1500)
        self.assertEqual(index['auxiliary_rows'],3000)
        self.assertEqual(len(index['steps']),1500)
        self.assertEqual(index['filesystem_timestamp_reconciliation'],r.FLAG)
        self.assertEqual(index['reconciliation_evidence']['exact_exceptions'],list(r.EXACT_EXCEPTIONS.values()))
        self.assertTrue(index['reconciliation_evidence']['all_other_original_checks_preserved'])
        self.assertTrue(index['reconciliation_evidence']['strict_logical_completed_to_next_started_order'])
        self.assertEqual(cp.step_record(bundle,1499)['entries'],bundle['schedule']['entries'][2998:3000])

    def test_loader_requires_explicit_reconciliation_flag(self):
        with tempfile.TemporaryDirectory(dir=c.HERE)as tmp:
            root=Path(tmp);cp.save(root/'cache-index.json',{'kind':'unapproved'})
            with patch.object(cp,'root_path',return_value=root),patch.object(r,'audit')as audit:
                with self.assertRaisesRegex(ValueError,'named exact reconciliation flag'):
                    r.load_complete(root)
                audit.assert_not_called()

    def test_only_index_created_and_never_overwritten_fixture(self):
        with tempfile.TemporaryDirectory(dir=c.HERE)as tmp:
            root=Path(tmp)
            bundle={'root':root,'schedule':{},'index':{'filesystem_timestamp_reconciliation':r.FLAG}}
            with patch.object(cp,'root_path',return_value=root),patch.object(r,'audit',return_value=bundle):
                r.finalize(root)
                self.assertEqual({p.name for p in root.iterdir()},{'cache-index.json'})
                self.assertEqual(r.load_complete(root),bundle)
                with self.assertRaisesRegex(ValueError,'already exists'):
                    r.finalize(root)


if __name__=='__main__':unittest.main()
