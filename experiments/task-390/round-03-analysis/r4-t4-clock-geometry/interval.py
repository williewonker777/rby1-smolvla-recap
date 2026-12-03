"""Static corner-hull aperture check at original and sampled approach poses."""

from itertools import product
from pathlib import Path

import numpy as np

from check import CASE, CLOCK, GEOM, HERE, load, load_geometry, need, parent_arrays, sha, validate_true_clock, write


INTERVALS = ((.040, .045), (.040, .050))


def snapshot(g, q, left1, left2):
    qq = q.copy()
    qq[g.fids] = [-left1, left2]
    g.r.fk(qq)
    result = {}
    for label, body, local in g.shapes:
        transform = g.r.pose(body)
        result[label] = (transform.rotation.copy(), transform.translation.copy(), local)
    return result


def swept_interval(g, math, q, low, high, inflation=.002):
    # Four independent aperture corners bound the rigid meshes of two
    # translation-only joints with all other q coordinates held fixed.
    corners = {(i, j): snapshot(g, q, i, j) for i, j in product((low, high), repeat=2)}
    mix = {f: snapshot(g, q, low + f*(high-low), low+(1-f)*(high-low))
           for f in (.25, .5, .75, .37)}
    pairs = []
    for label in corners[(low, low)]:
        R, _, local = corners[(low, low)][label]
        translations = {c: v[label][1] for c, v in corners.items()}
        need(all(np.allclose(v[label][0], R, rtol=0., atol=1e-12) for v in corners.values()),
             "gripper joint changes link rotation")
        for f, current in mix.items():
            got, position, _ = current[label]
            convex_t = (translations[low, low]*(1-f)*f + translations[high, low]*f*f
                        + translations[low, high]*(1-f)*(1-f) + translations[high, high]*f*(1-f))
            need(np.allclose(got, R, rtol=0., atol=1e-12) and np.allclose(position, convex_t, rtol=0., atol=1e-10),
                 "aperture transform is not independently affine")
        pts = np.concatenate([local@R.T + t for t in translations.values()], axis=0)
        A = None
        for collider, ob, B in g.obs:
            if np.any(pts.max(0)+2*inflation < ob.min(0)) or np.any(ob.max(0)+2*inflation < pts.min(0)):
                continue
            if A is None:
                A = math.ConvexHull(pts).equations
            planes = np.vstack((A, B))
            test = math.linprog(np.zeros(3), A_ub=planes[:, :3], b_ub=-planes[:, 3]+inflation,
                                bounds=[(None, None)]*3, method="highs")
            need(test.status in (0, 2), "unexpected numerical solver status")
            if test.success:
                pairs.append([label, collider])
    return pairs


def main():
    prevpath = HERE / "static-clock-geometry.json"
    prev = load(prevpath)
    need(prev["inputs_sha256"] == sha(HERE/"inputs.json") and prev["source"]["geometry_proxy_source_sha256"] == sha(GEOM),
         "changed fixed pose candidate input")
    source = dict(script_sha256=sha(Path(__file__)), discrete_geometry_probe_sha256=sha(prevpath),
                  exact_scope="one q at a time, no continuous arm path/physics/coverage proof",
                  intervals_m=INTERVALS, only_physical_train=True, no_approval_for_actual_launch=True)
    write(HERE/"interval-prechoice.json", source)
    m = load_geometry()
    g = m.Geometry()
    joints = [g.r.model.joints[g.r.model.getJointId(name)]
              for name in ("gripper_finger_l1", "gripper_finger_l2")]
    need(all(j.nq == j.nv == 1 and j.shortname() == "JointModelPrismaticUnaligned" for j in joints),
         "authored left fingers not one-dimensional prismatic")
    data = []
    for seed in CASE:
        state, h, context, _, stamp = parent_arrays(seed, prev["source"]["scene_sha256"])
        travel = validate_true_clock(h, context, CLOCK)
        solves = []
        original = m.solve_arm

        def traced(*args, **kwargs):
            q, ep, er = original(*args, **kwargs)
            solves.append(q.copy())
            return q, ep, er

        m.solve_arm = traced
        try:
            result = m.candidate(g, state, h, travel, CLOCK)
        finally:
            m.solve_arm = original
        want = next(row["fixed_prior_pose_static_proxy"] for row in prev["cases"] if row["seed"] == seed)
        need(result == want and len(solves) == 41, "different pose sampled or changed calculations")
        original_q = g.config(state[CLOCK], .045)
        windows = {(a, b):[] for a, b in INTERVALS}
        for step, q in enumerate([original_q, *solves[1:]]):
            for a, b in INTERVALS:
                windows[a, b].append(dict(pose_step=step, intersections=swept_interval(g, m, q, a, b)))
        for a, b in INTERVALS:
            hits = [row for row in windows[a, b] if row["intersections"]]
            print(seed, a, b, "clear sampled configurations", 41 - len(hits), "/41", "obstructions", hits)
        data.append(dict(seed=seed, q0_is_actual_original_frame=True, FK_configs_per_interval=41,
            no_live_manipulation=True, raw_replay_hash=stamp["replay_sha256"],
            intervals=[dict(low_m=a, high_m=b, sampled_poses=windows[a, b],
                  clear=sum(not row["intersections"] for row in windows[a, b])) for a, b in INTERVALS]))
    f = HERE/"interval-corner-audit.json"
    write(f, dict(kind="true-grid-t4-static-independent-finger-aperture-bounding-v1",
        source=source, preregistered_result_scope_sha256=sha(HERE/"interval-prechoice.json"),
        both_fingers_independently_varied=True, per_shape_inflation_m=.002,
        not_a_continuous_arm_path_or_full_scene_clearance_certificate=True, measured_finger_aperture_unknown=True,
        actual_interventions_or_successes=0, cases=data))
    print("Independent static aperture-corner check SHA",sha(f))


if __name__ == "__main__":
    main()
