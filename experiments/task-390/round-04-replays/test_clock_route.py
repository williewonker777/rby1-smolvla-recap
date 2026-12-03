import ast
import unittest
from types import SimpleNamespace

import clock_t1 as c
from repair import decisions, TASKS, SEEDS, load, audit_physical


class Entry:
    def __init__(self, deny=False):
        self.called=[]
        self.deny=deny

    def observe(self,t,*_):
        self.called.append(t)
        if t<c.CUT:
            return None
        if self.deny:
            raise ValueError(c.FALLBACK_REASON)
        return {"detector":"live stock fixture"}


class Native(unittest.TestCase):
    def test_new_seams_do_not_change_the_stock_teacher_or_predicate(self):
        a=ast.parse(c.SOURCE.read_text())
        b=ast.parse(c.transform())
        for name in ("recovery_plan","failure_evidence"):
            x,y=[next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name) for tree in (a,b)]
            self.assertEqual(ast.dump(x),ast.dump(y))
        old,new=[next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="main") for tree in (a,b)]
        self.assertNotEqual(ast.dump(old),ast.dump(new))
        self.assertEqual(c.transform().count('                    teacher.plan = recovery_plan(teacher)'),1)

    def test_only_one_case_replaces_stock_and_honors_parent_failure(self):
        rows={(t,s):{"original_success":s==4041} for t in TASKS for s in SEEDS}
        pop=decisions(rows)
        self.assertEqual(len(pop),50)
        self.assertEqual([(row["task"],row["seed"]) for row in pop if row["entry_route"]==c.ROUTE],[c.KEY])
        self.assertEqual(sum(row["run_teacher"] for row in pop),40)

    def test_gate_no_earlier_or_late_teacher_and_no_broad_fallback(self):
        for refuse in (True, False):
            run=c.Runtime(SimpleNamespace(NativeLeaf=lambda:Entry(refuse)),"pinned")
            for t in range(100):
                self.assertIsNone(run.before(t,None,None,None))
            status=run.before(100,None,None,None)
            self.assertEqual(status is None,refuse)
            if refuse:
                self.assertIsNone(run.before(101,None,None,None))
            else:
                with self.assertRaises(ValueError):
                    run.before(101,None,None,None)
            self.assertEqual(run.entry.called, list(range(101)))
            self.assertIs(run.terminal_route(None if refuse else 100)["old_teacher_plan"],True)
            with self.assertRaises(ValueError):
                run.terminal_route(90)
        def unsafe():
            raise ValueError("different exact states")
        with self.assertRaisesRegex(ValueError,"states"):
            c.checked_object_gate(unsafe)

    def test_real_existing_sealed_t1_parent_load_no_physics(self):
        binding=c.bindings()
        l=c.leaf()
        original=load(l.PARENT/"manifest.json")
        mod=c.compose(l.PARENT,original,binding)
        self.assertEqual(mod.validate_parent(l.PARENT),original)
        self.assertEqual(mod._native_clock.entry.expected["states"].shape,(542,16))
        with self.assertRaisesRegex(ValueError,"route changed"):
            c.compose(l.PARENT,dict(original,seed=4041),binding)


if __name__=="__main__":
    unittest.main()
