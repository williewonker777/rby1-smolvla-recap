"""CPU-only exact TRAIN and fake-sensor tests; no evaluator results or physics."""
import ast
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pilot as p
import guards as g


class ExactInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w, cls.parent, cls.contract = p.binding()

    def test_only_same_actual_failed_parent_and_native_clock(self):
        self.assertEqual(self.contract["seed"], 4037)
        self.assertEqual(self.contract["cut"], 200)
        self.assertEqual(self.contract["raw_parent_provenance"]["exact_parent_controls_replayed"], 516)
        self.assertFalse(self.parent["success_original"])
        self.assertFalse(self.contract["evaluation_use"])
        self.assertFalse(self.contract["automatic_ingestion_or_training"])
        self.assertEqual(p.sha(p.OLD_CALIBRATED), "109531e0891e009ff07209aa453b8d6608c98e154caeb391da240ffc00c0a570")
        self.assertGreater(abs(self.w[4][-1]["progress"]-.10433662682771683), .002)

    def assess(self, **overrides):
        q, a, target, h, ctx, _ = self.w
        params = dict(t=200, states16=q, applied_actions16=a, simulator_targets=target,
                      observations=h, drawer_context=ctx,
                      measured_joint_positions=dict(zip(g.FINGER_JOINTS, [-.043, .044], strict=True)))
        params.update(overrides)
        return p.admission.decision(self.w, **params)

    def test_exact_data_mock_aperture_only_admits_shape_not_physics(self):
        result, why = self.assess()
        self.assertIsNone(why)
        self.assertFalse(result["physical_intervention_authorized"])

    def test_any_changed_prefix_or_pre_state_or_time_is_refused(self):
        for key, original in zip(("states16", "applied_actions16", "simulator_targets", "observations"), self.w[:4], strict=True):
            changed = original.copy(); changed[-1, 0] += .00001
            self.assertIsNone(self.assess(**{key: changed})[0])
        self.assertIsNone(self.assess(t=201)[0])
        ctx = copy.deepcopy(self.w[4]); ctx[-1]["progress"] += .00001
        self.assertIsNone(self.assess(drawer_context=ctx)[0])

    def test_original_collector_hook_really_exists(self):
        tree = ast.parse(p.BASE.read_text())
        main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
        text = ast.unparse(main)
        for snippet in ("env.get_q()", "observe_target(env, history)", "failure_evidence(history, contexts, m['task'])",
                        "env.apply(target)", "env.action(env.get_q(), teacher.step())", "teacher.plan = recovery_plan(teacher, context)"):
            self.assertIn(snippet, text)
        self.assertNotIn("latest_r3_drawer", p.BASE.read_text())

    def test_authored_collider_and_body_paths_match_pinned_scene(self):
        helper = p.evidence.load_geometry()
        from pxr import UsdPhysics
        stage = helper.Usd.Stage.Open(str(p.P / "environments/T04.usd"))
        for path in (g.SCENE_BODY, *g.FINGER_ACTORS):
            prim = stage.GetPrimAtPath(path)
            self.assertTrue(prim.IsValid() and prim.HasAPI(UsdPhysics.RigidBodyAPI), path)
        for path in (g.HANDLE, *g.FINGER_COLLIDERS):
            prim = stage.GetPrimAtPath(path)
            self.assertTrue(prim.IsValid() and prim.HasAPI(UsdPhysics.CollisionAPI), path)
        geom = helper.Geometry()
        actual = {str(pr.GetPath()).rsplit("/", 1)[-1] for pr in stage.Traverse()
                  if str(pr.GetPath()).startswith(g.SCENE_BODY+"/Collisions/") and pr.HasAPI(UsdPhysics.CollisionAPI)}
        self.assertEqual({name for name, _ in geom.raw}, actual)


class Safety(unittest.TestCase):
    def env(self):
        names = [f"left_arm_{i}" for i in range(7)]+[f"right_arm_{i}" for i in range(7)]+list(g.FINGER_JOINTS)+["gripper_finger_r1", "gripper_finger_r2"]
        q = np.r_[np.arange(14)/100, -.043, .044, -.045, .045]
        return SimpleNamespace(names=names, get_q=lambda: q.copy(), fingers={"left": [14, 15], "right": [16, 17]},
            target=np.ones(18), arms={"left": np.arange(7), "right": np.arange(7, 14)},
            grip_open={"left": False, "right": True}, time=12.)

    def test_sensor_not_command_target_and_mapping_required(self):
        env = self.env()
        self.assertEqual(g.measured_fingers(env), {g.FINGER_JOINTS[0]: -.043, g.FINGER_JOINTS[1]: .044})
        env.fingers["left"] = [15, 14]
        with self.assertRaisesRegex(ValueError, "mapping"): g.measured_fingers(env)

    def test_independent_signed_apertures_no_epsilon_relaxation(self):
        for a, b in ((-.04, .045), (-.045, .04), (-.042, .043)):
            self.assertTrue(g.aperture_ok(dict(zip(g.FINGER_JOINTS, (a, b), strict=True))))
        for a, b in ((.04, .04), (-.04500001, .04), (-.04, .050), (-.039999, .043), (False, .04), (float("nan"), .04)):
            self.assertFalse(g.aperture_ok(dict(zip(g.FINGER_JOINTS, (a, b), strict=True))))

    def contact(self, **changes):
        row = dict(robot=g.FINGER_ACTORS[0], scene=g.SCENE_BODY, robot_collider=g.FINGER_COLLIDERS[0],
                   scene_collider=g.HANDLE, max_impulse=.01, contact_count=1)
        row.update(changes); return row

    def test_body_name_is_not_enough_to_allow_finger_contact(self):
        row = self.contact()
        self.assertFalse(g.contact_veto([row], True))
        self.assertTrue(g.contact_veto([row], False))
        for field, value in (("scene_collider", g.HANDLE.replace("Collider1_m", "Collider4_m")),
                             ("robot", "/World/Robot/left_gripper/ee_left"),
                             ("robot_collider", "/unknown"), ("scene", g.FINGER_ACTORS[1]),
                             ("max_impulse", float("nan"))):
            self.assertTrue(g.contact_veto([self.contact(**{field: value})], True))

    def test_headers_retain_collider_and_impulses_and_missing_fields_fail(self):
        h = SimpleNamespace(actor0=g.SCENE_BODY, actor1=g.FINGER_ACTORS[0], collider0=g.HANDLE,
                            collider1=g.FINGER_COLLIDERS[0], contact_data_offset=0, num_contact_data=1)
        rows = g.contact_rows([h], [SimpleNamespace(impulse=[.01, 0., 0.])], lambda s: s)
        self.assertEqual(rows, [self.contact()])
        del h.collider0
        with self.assertRaises(AttributeError):
            g.contact_rows([h], [SimpleNamespace(impulse=[.01, 0., 0.])], lambda s: s)

    def test_nonfinite_impulse_is_not_absent_contact(self):
        h = SimpleNamespace(actor0=g.FINGER_ACTORS[0], actor1=g.SCENE_BODY, collider0=g.FINGER_COLLIDERS[0],
                            collider1=g.HANDLE, contact_data_offset=0, num_contact_data=1)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            g.contact_rows([h], [SimpleNamespace(impulse=[float("nan"), 0., 0.])], lambda s: s)

    def test_only_handle_finger_convex_overlap_is_allowed_when_closing(self):
        good = [next(iter(g.ALLOWED_GEOMETRY))]
        self.assertTrue(g.geometry_veto(good, False)); self.assertFalse(g.geometry_veto(good, True))
        self.assertTrue(g.geometry_veto([["ee_left/collision_hull_body", Path(g.HANDLE).name]], True))
        self.assertTrue(g.geometry_veto([["ee_finger_l1/collisions/finger_mesh", "Collider4"]], True))

    def test_regression_callback_missing_measurement_all_veto(self):
        params = dict(initial=.11120636761188507, travel=.11120636761188507,
                      measured=g.measured_fingers(self.env()), contacts=[], hits=[], allow_handle=False)
        self.assertIsNone(g.safety_reason(**params))
        self.assertEqual(g.safety_reason(**dict(params, travel=params["initial"]-.002001)), "drawer_progress_regressed")
        self.assertEqual(g.safety_reason(**dict(params, callback_error="missing")), "contact_callback_unverified")
        self.assertEqual(g.safety_reason(**dict(params, measured={})), "measured_fingers_outside_40_45mm")

    def test_abort_is_open_measured_hold_no_return_to_unverified_pose(self):
        env = self.env(); o = SimpleNamespace(env=env, notes={}, active={}, joint_goal={})
        loop = g.open_hold(o, "test")
        for _ in range(3):
            next(loop)
            self.assertTrue(env.grip_open["left"])
            self.assertTrue(np.array_equal(o.joint_goal["left"], env.get_q()[env.arms["left"]]))
        self.assertIn("open_hold", o.stage)

    def test_open_hold_replacement_does_not_double_finger_slew(self):
        env = self.env(); env.target = env.get_q(); env.target[14:16] = [-.02, .02]
        def finger_step():
            for side, ids in env.fingers.items():
                opening = .045 if env.grip_open[side] else 0.
                env.target[ids] += np.clip(np.array([-opening, opening])-env.target[ids], -.004, .004)
        env.finger_step = finger_step
        runtime = p.Runtime.__new__(p.Runtime)
        runtime.env = env; runtime.allow_handle = False; runtime.teacher = None; runtime.frames = [{}]
        runtime.check_current = lambda allow: "test_abort"
        def original(q, goals): finger_step(); return env.target.copy()
        runtime.original_action = original
        result = runtime.action(env.get_q(), {})
        self.assertTrue(np.allclose(result[14:16], [-.024, .024], rtol=0, atol=1e-12))
        self.assertTrue(np.array_equal(result[:14], env.get_q()[:14]))
        self.assertTrue(env.grip_open["left"])


class Authorization(unittest.TestCase):
    def test_active_science_never_reads_result(self):
        ev = Mock()
        with self.assertRaisesRegex(ValueError, "do not read"):
            p.science_gate(lambda: True, ev)
        ev.audit_result.assert_not_called()

    def test_only_independently_audited_scientific_terminal_is_permitted(self):
        for status in ("operational", "completed_no_promotion", "pending"):
            ev = Mock(); ev.audit_result.return_value = dict(status=status)
            with self.assertRaises(ValueError): p.science_gate(lambda: False, ev)
        ev = Mock(); ev.audit_result.return_value = dict(status="scientific", phase="development", complete_evidence=False,
                                                       path="fake-terminal", terminal_sha256="hash")
        self.assertEqual(p.science_gate(lambda: False, ev)["terminal_sha256"], "hash")
        states = iter([False, True])
        with self.assertRaisesRegex(ValueError, "resumed"):
            p.science_gate(lambda: next(states), ev)

    def test_registration_and_run_fail_before_writes_without_scientific_gate(self):
        with patch.object(p, "science_gate", side_effect=ValueError("active")), patch.object(p, "write") as write:
            with self.assertRaisesRegex(ValueError, "active"): p.register()
            with self.assertRaisesRegex(ValueError, "active"): p.run(p.PARENT, p.OUTPUT)
            write.assert_not_called()

    def test_direct_python_is_not_a_metered_trial(self):
        with self.assertRaises(ValueError): p.require_meter()

    def test_preparation_has_not_created_physical_or_registration_artifacts(self):
        for file in (p.REG, p.STARTED, p.OUTPUT, p.AUDIT):
            self.assertFalse(file.exists(), file)


if __name__ == "__main__":
    unittest.main()
