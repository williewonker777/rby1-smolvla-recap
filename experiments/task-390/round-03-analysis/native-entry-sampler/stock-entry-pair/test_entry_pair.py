import unittest
import numpy as np

from entry_pair import CHUNK, KEYS, VIEWS, raw_identity, metric


class TensorStub:
    """Only the source-row interface; actual CPU dataset and R5 are verified separately."""
    def __init__(self,v):
        self.v=np.asarray(v)

    def numpy(self):
        return self.v

    def any(self):
        return self.v.any()

    def __int__(self):
        return int(self.v)

    @property
    def ndim(self):
        return self.v.ndim

    @property
    def shape(self):
        return self.v.shape


class Integrity(unittest.TestCase):
    def setUp(self):
        self.s=np.zeros(16)
        self.a=np.zeros((CHUNK,16))
        self.e={"physical_episode_index":0,"instruction":"pinned train row"}
        self.row={"episode_index":TensorStub(0),"frame_index":TensorStub(100),"task":self.e["instruction"],
                  "observation.state":TensorStub(self.s[None]),"action":TensorStub(self.a),
                  "action_is_pad":TensorStub(np.zeros(CHUNK,bool)),
                  **{k:TensorStub(np.zeros((3,2,2))) for k in VIEWS},
                  **{k+"_is_pad":TensorStub([False]) for k in KEYS}}

    def test_exact_stock_view(self):
        self.assertIs(raw_identity(self.row,self.e,100,self.s,self.a),self.row)

    def test_rejects_temporal_splice_and_pad(self):
        other=self.a.copy();other[49,15]=1
        for delta in ({"frame_index":TensorStub(101)},{"action":TensorStub(other)},
                      {"action_is_pad":TensorStub([True]*CHUNK)},{"observation.state":TensorStub(self.s)},
                      {"observation.images.front_is_pad":TensorStub([True])}):
            with self.subTest(keys=list(delta)),self.assertRaises(ValueError):
                raw_identity({**self.row,**delta},self.e,100,self.s,self.a)

    def test_left_grip_count_prevents_chained_boolean_error(self):
        predicted=np.zeros((4,CHUNK,16))
        teacher=self.a.copy();teacher[:,15]=1
        predicted[2:,40:,15]=1
        a=metric(predicted,self.a,teacher)
        self.assertEqual(a["50"]["parent_camera_teacher_left_grip_misses"],[50,50])
        self.assertEqual(a["50"]["child_camera_teacher_left_grip_misses"],[40,40])


if __name__=="__main__":
    unittest.main()
