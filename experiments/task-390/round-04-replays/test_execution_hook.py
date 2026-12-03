"""Execute the actual transformed loop with fake physics to catch integration drift.

Uses archived action/state arrays, but always synthetic object/vision/simulator
behavior. This does not create training data or claim a successful admission.
"""
import ast
from types import SimpleNamespace
import unittest

import numpy as np
import clock_t1 as c


class NoTeacherLoop(unittest.TestCase):
    def test_real_source_transformed_loop_preserves_every_logged_control_on_gate_absence(self):
        d=c.leaf()
        runtime=c.Runtime(d,"generated-patch-test")
        a=d.load_inputs()
        loop=next(n for n in ast.walk(ast.parse(c.transform())) if isinstance(n,ast.For)
                  and isinstance(n.target,ast.Name) and n.target.id=="t")
        applied=[]
        frames=[]
        def forbidden(*_):
            raise AssertionError("must not construct or move a teacher")
        def apply(target):
            np.testing.assert_array_equal(target,a["simulator_targets"][len(applied)])
            applied.append(target.copy())
        env=SimpleNamespace(success=SimpleNamespace(update=lambda:None,success_original=False),
             grab=False,grip_open={"right":True,"left":True},target=np.zeros(18),apply=apply,
             get_q=lambda:None,fk=lambda q:None,tcp=lambda side:(np.zeros(3),None),time=0.,
             object_center=lambda key: np.array([0.,0.,.8 if len(applied)<45 else 1.]),
             object_pose=lambda key:(None,None),success_key=lambda key:key,
             action=forbidden)
        ns=dict(teacher=None,history=[],states=[],actions=[],targets=[],times=[],stages=[],boundary=None,
                replay_error=0.,horizon=542,env=env, obj="bowl",source=a,np=np,
                observe=lambda:(a["states"][len(applied)],{},a["camera_times"][len(applied)]),
                ds=SimpleNamespace(add_frame=frames.append),m={"instruction":"CPU simulation of loop only"},
                pinocchio=SimpleNamespace(Quaternion=lambda _:SimpleNamespace(coeffs=lambda:np.array([0.,0.,0.,1.]))),
                Oracle=forbidden,recovery_plan=forbidden,_native_clock=runtime)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[loop],type_ignores=[])),"clock_t1_actual_loop","exec"),ns)
        self.assertEqual(len(frames),542)
        self.assertEqual(ns["replay_error"],0.)
        self.assertIsNone(ns["teacher"])
        self.assertEqual(runtime.terminal_route(ns["boundary"])["status"],"stock_object_gate_absent_no_teacher")
        np.testing.assert_array_equal(ns["actions"],a["actions"])
        np.testing.assert_array_equal(ns["states"],a["states"])
        np.testing.assert_array_equal(applied,a["simulator_targets"])
        np.testing.assert_array_equal(ns["times"],a["camera_times"])


if __name__=="__main__":
    unittest.main()
