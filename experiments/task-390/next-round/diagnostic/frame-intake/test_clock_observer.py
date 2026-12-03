"""Exercise the observer against real saved TRAIN rows, not a training run."""
import copy
import json
from pathlib import Path
import unittest

import numpy as np

import clock_observer as c

N = Path(__file__).resolve().parents[2]


class ClockTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        doc = json.loads((N/"corpus.json").read_text())
        cls.episodes = {e["episode_index"]: e for e in doc["episodes"]}
        cls.latest = [e for e in cls.episodes.values()
                      if 4030 <= e["seed"] <= 4034 and e["source"] == "scripted_recovery"
                      and e["correction_verified"]]
        cls.off = next(e for e in cls.latest if e["task"] == "T3" and e["seed"] == 4030)
        cls.aligned = next(e for e in cls.episodes.values() if e.get("correction_verified") and e["actor_start"] % 50 == 0)
        cls.failed = next(e for e in cls.episodes.values() if e["seed"] == 4032 and e["task"] == "T4"
                          and e["source"] == "scripted_recovery")

    def actual_meta(self, e, t):
        import pyarrow.parquet as pq
        [p] = (Path(e["dataset_root"])/"data").rglob("*.parquet")
        a = pq.read_table(p, columns=["frame_index", "episode_index"])
        j = e["row_start"]+t
        return a["frame_index"][j].as_py(), a["episode_index"][j].as_py()

    def batch(self, entries):
        out = dict(iter_global_episode=[], iter_source=[], iter_task=[], iter_family=[], iter_verified=[],
                   episode_index=[], frame_index=[], action_is_pad=[])
        for e, t in entries:
            frame, ep = self.actual_meta(e, t)
            assert (frame, ep) == (t, e["physical_episode_index"])
            out["iter_global_episode"].append(e["episode_index"])
            out["iter_source"].append(e["source"])
            out["iter_task"].append(e["task"])
            out["iter_family"].append(e["family"])
            out["iter_verified"].append(int(e["source"] == "scripted_recovery"))
            out["episode_index"].append(ep)
            out["frame_index"].append(frame)
            out["action_is_pad"].append([t+k >= e["preterminal_actions"] for k in range(50)])
        for key in ("iter_global_episode", "iter_verified", "episode_index", "frame_index", "action_is_pad"):
            out[key] = np.asarray(out[key])
        return out

    def stock(self, rows):
        from iter_recap_specialist import episode_draw_counts
        b = self.batch(rows)
        probe = copy.deepcopy(b)
        v = episode_draw_counts(b, self.episodes)
        got = c.instrument_draw_counter(episode_draw_counts)(probe, self.episodes)
        self.assertEqual({k: val for k,val in got.items() if not k.startswith(c.KEY_PREFIX)}, v)
        self.assertEqual(probe.keys(), b.keys())
        for k,val in b.items():
            if isinstance(val, np.ndarray):
                np.testing.assert_array_equal(val, probe[k])
            else:
                self.assertEqual(val, probe[k])
        return got

    def test_stock_behavior_preserved_and_four_decision_roles(self):
        self.assertEqual(len(self.latest), 23)
        self.assertTrue(all(e["actor_start"] % 50 for e in self.latest))
        a, b = self.off, self.aligned
        t = a["actor_start"]
        point = (t+49)//50*50
        rows = [(a,t), (a,point), (a,point+1), (b,b["actor_start"])]
        result = self.stock(rows)
        result.update(updates=1, scripted_recovery=4, verified_script=4)
        r = c.audit_receipt(self.episodes, dict(optimizer_consumed_counts=result, steps=1, batch_size=4))
        self.assertEqual(r["draws"], 4)
        self.assertEqual(r["teacher_episodes_seen"], 2)
        self.assertEqual(r["by_decision_role"],
            {"teacher_entry_on_clock":1, "teacher_entry_off_clock":1,
             "teacher_continuation_on_clock":1, "teacher_continuation_off_clock":1})
        self.assertEqual(r["true_on_clock_entry_covered_teacher_episodes"], [b["episode_index"]])

    def test_current_real_receipt_cannot_prove_frame_intake(self):
        old = json.loads((N/"specialist-ready/actor_run.json").read_text())
        with self.assertRaisesRegex(ValueError, "missing frame counts"):
            c.audit_receipt(self.episodes, old)

    def test_ordinary_autonomous_rows_are_kept(self):
        auto = next(e for e in self.episodes.values() if e["source"] == "autonomous" and e["calibration"])
        script = self.off
        counts = self.stock([(auto,0),(script,script["actor_start"])])
        counts.update(updates=1, autonomous=1, scripted_recovery=1, verified_script=1)
        result = c.audit_receipt(self.episodes, dict(optimizer_consumed_counts=counts, steps=1, batch_size=2))
        self.assertEqual(result["by_source"], {"autonomous":1,"scripted_recovery":1})
        self.assertEqual(result["by_decision_role"]["ordinary"],1)

    def test_no_failed_teacher_or_replayed_prefix_entering_policy(self):
        for e,t in [(self.off,self.off["actor_start"]-1), (self.failed,self.failed["actor_start"])]:
            with self.assertRaises(ValueError):
                c.classify_batch(self.batch([(e,t)]), self.episodes)

    def test_exact_padding_and_metadata_must_match(self):
        e = self.off
        a = self.batch([(e,e["preterminal_actions"]-2)])
        self.assertEqual(sum(c.classify_batch(a,self.episodes).values()),1)
        for key,val in [("episode_index", 3), ("iter_verified", 0), ("iter_family", "T9:4030")]:
            b = copy.deepcopy(a)
            b[key][0] = val
            with self.assertRaises(ValueError):
                c.classify_batch(b,self.episodes)
        a["action_is_pad"][0][0]=True
        with self.assertRaisesRegex(ValueError, "padding"):
            c.classify_batch(a,self.episodes)

    def test_counts_cannot_be_silently_relabelled(self):
        e = self.off
        got = self.stock([(e,e["actor_start"])])
        got.update(updates=1, scripted_recovery=1, verified_script=1)
        new = dict(optimizer_consumed_counts=got, steps=1, batch_size=1)
        c.audit_receipt(self.episodes,new)
        got[f"episode:{e['episode_index']}"]=2
        with self.assertRaisesRegex(ValueError,"episode counts disagree"):
            c.audit_receipt(self.episodes,new)


if __name__ == "__main__":
    unittest.main()
