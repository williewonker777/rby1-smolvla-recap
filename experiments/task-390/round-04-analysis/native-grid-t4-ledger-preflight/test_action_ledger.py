import ast
from types import SimpleNamespace
import hashlib
import json
from pathlib import Path
import unittest
import numpy as np
from action_ledger import ExactActionLedger

HERE = Path(__file__).resolve().parent
E = HERE.parents[1]
PARENT = E/'round-03-acquisition/autonomous/train/T4/seed-4037'


class LedgerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = PARENT/'execution.npz'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == '0775b27a93518ce5c46e81ebfbff9e81ab51efd0c6f7648adb0d4cf20bb6f08f'
        with np.load(path, allow_pickle=False) as z:
            cls.actions, cls.targets = z['actions'][:200].copy(), z['simulator_targets'][:200].copy()
        cls.names = json.loads((PARENT/'manifest.json').read_text())['joint_names']

    def replay(self, actions=None, targets=None):
        actions = self.actions if actions is None else actions
        targets = self.targets if targets is None else targets
        ledger, applied = ExactActionLedger(), []
        for t, (action, target) in enumerate(zip(actions, targets, strict=True)):
            flags = tuple(bool(v > .5) for v in action[14:])
            ledger.selected(t, action, target, flags)
            ledger.apply(t, target, flags, lambda x: applied.append(x.copy()))
        return ledger, applied

    def test_actual_first200_exact_three_ledgers(self):
        ledger, applied = self.replay()
        a, f, t = ledger.verify_prefix(self.actions, self.targets, 200)
        np.testing.assert_array_equal(a, self.actions)
        np.testing.assert_array_equal(t, applied)
        np.testing.assert_array_equal(f, self.actions[:, 14:] > .5)
        self.assertEqual(np.count_nonzero(a[:, 14:] != f), 400)

    def test_actual_collector_selection_boundary(self):
        path = E/'followup/code/iter_recap_drawer_followup.py'
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         '8a6dd454cf0402ea29b652dfd148621108fa1790442763729f159be20e5ade91')
        tree = ast.parse(path.read_text())
        branch = next(n for n in ast.walk(tree) if isinstance(n, ast.If) and n.body
                      and isinstance(n.body[0], ast.Assign)
                      and ast.unparse(n.body[0]).startswith("action = source['actions'][t].copy()"))
        # Execute unchanged actual replay action-selection body, no simulator.
        code = compile(ast.fix_missing_locations(ast.Module(body=branch.body, type_ignores=[])), str(path), 'exec')
        env = SimpleNamespace(target=np.zeros(18), grip_open={})
        ns = dict(source={'actions': self.actions, 'simulator_targets': self.targets}, env=env)
        ledger = ExactActionLedger()
        for t in range(200):
            ns['t'] = t; exec(code, ns)
            flags = (env.grip_open['right'], env.grip_open['left'])
            ledger.selected(t, ns['action'], ns['target'], flags)
            ledger.apply(t, ns['target'], flags, lambda _: None)
        ledger.verify_prefix(self.actions, self.targets, 200)

    def test_mutating_callback_poisoned(self):
        l = ExactActionLedger(); target = self.targets[0].copy()
        l.selected(0, self.actions[0], target, (True, True))
        def mutate(x): x[0] += .0001
        with self.assertRaises(ValueError): l.apply(0, target, (True, True), mutate)
        self.assertTrue(l.failed)
        self.assertEqual(len(l.arrays()[0]), 0)

    def test_old_binary_reconstruction_is_rejected(self):
        bad = self.actions.copy(); bad[:, 14:] = bad[:, 14:] > .5
        ledger, _ = self.replay(actions=bad)
        with self.assertRaises(ValueError): ledger.verify_prefix(self.actions, self.targets, 200)

    def test_changed_target_and_raw_action_each_rejected(self):
        for field in ('action', 'target'):
            actions, targets = self.actions.copy(), self.targets.copy()
            (actions if field == 'action' else targets)[117, 0] += .0001
            ledger, _ = self.replay(actions, targets)
            with self.assertRaises(ValueError): ledger.verify_prefix(self.actions, self.targets, 200)

    def test_actual_callback_target_change_rejected_before_apply(self):
        l = ExactActionLedger(); flags = (True, True)
        l.selected(0, self.actions[0], self.targets[0], flags)
        target = self.targets[0].copy(); target[0] += .0001
        called = []
        with self.assertRaises(ValueError): l.apply(0, target, flags, called.append)
        self.assertFalse(called)
        with self.assertRaises(ValueError): l.apply(0, self.targets[0], flags, called.append)

    def test_callback_failure_cannot_commit_or_resume(self):
        l = ExactActionLedger(); l.selected(0, self.actions[0], self.targets[0], (True, True))
        def fail(_): raise RuntimeError('physical apply unknown')
        with self.assertRaises(RuntimeError): l.apply(0, self.targets[0], (True, True), fail)
        self.assertEqual(len(l.arrays()[0]), 0)
        with self.assertRaises(ValueError): l.selected(0, self.actions[0], self.targets[0], (True, True))

    def test_threshold_boundaries_no_clipping(self):
        for values in ((-.2, 1.2), (.5, .50001), (.4999, .5)):
            a = self.actions[0].copy(); a[14:] = values
            l = ExactActionLedger(); flags = tuple(bool(v > .5) for v in a[14:])
            l.selected(0, a, self.targets[0], flags)
            l.apply(0, self.targets[0], flags, lambda _: None)
            l.verify_prefix(a[None], self.targets[:1], 1)

    def test_bad_flags_nonfinite_and_shape_rejected(self):
        for action, flags in ((self.actions[0], (1, 1)), (self.actions[0], (False, True)),
                              (np.full(16, np.nan), (True, True)), (np.zeros(15), (True, True))):
            with self.assertRaises(ValueError): ExactActionLedger().selected(0, action, self.targets[0], flags)

    def test_order_and_pending_rejected(self):
        for mode in ('missing', 'duplicate', 'pending', 'skip'):
            l = ExactActionLedger()
            with self.assertRaises(ValueError):
                if mode == 'missing': l.apply(0, self.targets[0], (True, True), lambda _: None)
                elif mode == 'skip': l.selected(1, self.actions[0], self.targets[0], (True, True))
                else:
                    l.selected(0, self.actions[0], self.targets[0], (True, True))
                    if mode == 'duplicate': l.selected(0, self.actions[0], self.targets[0], (True, True))
                    else: l.verify_prefix(self.actions[:1], self.targets[:1], 1)

    def test_input_and_output_copies(self):
        l, _ = self.replay(); a, _, t = l.arrays(); a[:] = 0; t[:] = 0
        l.verify_prefix(self.actions, self.targets, 200)


if __name__ == '__main__': unittest.main()
