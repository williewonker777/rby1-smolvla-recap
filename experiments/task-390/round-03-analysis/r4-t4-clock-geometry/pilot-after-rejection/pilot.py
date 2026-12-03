"""Unregistered, single TRAIN4037 pilot; explicit future scientific rejection gate."""
import argparse
from datetime import datetime
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
DIAG = HERE.parent
E = DIAG.parents[1]
W = E.parents[1] / "workspaces/task-387-rby1-smolvla-recap"
P = W / "lightwheel_rby1_transfer"
EVAL = E / "round-03-evaluation"
sys.path[:0] = [str(DIAG), str(E / "followup/code"), str(E / "next-round/code"),
                str(E / "code/train-lib"), str(E / "code"), str(P / "vla_lab/scripts"), str(P / "scripts")]
import admission_only as admission  # noqa: E402
import check as evidence  # noqa: E402
import guards  # noqa: E402

need, load, sha = evidence.need, evidence.load, evidence.sha
PARENT = E / "round-03-acquisition/autonomous/train/T4/seed-4037"
OUTPUT = HERE / "repairs"
CHILD = OUTPUT / "train/T4/seed-4037"
REG = HERE / "pilot-contract.json"
STARTED = HERE / "trial-started.json"
AUDIT = HERE / "physical-audit.json"
LABEL = "repair-r4-t4-4037-grid200-after-r5-rejection"
COMMAND = E / "logs" / (LABEL + "-command.txt")
METER = E / "logs" / (LABEL + "-usage.json")
BASE = E / "followup/code/iter_recap_drawer_followup.py"
OLD_CALIBRATED = E / "next-round/code/iter_recap_latest_drawer_repair.py"
PINNED = {
    "inputs.json": "d350332a02b2e60c46042a84c47d3fa605d5e15aad7bb440e6b735e9d743f852",
    "static-clock-geometry.json": "0bd6fba89b1666d52e182bfb32409b16dc1d064592e4f31ea7d634bae4a12717",
    "interval-corner-audit.json": "7a886c141cdd46b5eee7ef5578ae074183e65e246f9a7dc14116eebaa0dee2ef",
    "measured-history-timing-screen.json": "a53540c62f05b8cbf08e914ccd558092f9b55cb3f1a7c3a0d667da65ba53f8c9",
    "admission_only.py": "56ab16259c9e9fbb31bc1d0bd2ea356a4d73d9aa8aaf6a368956a8b9e704636e",
    "check.py": "1b6cef5614bc257c3ef2347c29ac849df905ccc068497eb1da9b654ed15db702",
}
R4 = "66d76fd1ef38b5e8384df5fa416d84a02d209d16f37944ddfc42a3b5560cef45"
PHYSX_STUB = W / "learena/lib/python3.11/site-packages/isaacsim/extscache/omni.physx-107.3.26+107.3.3.lx64.r.cp311.u353/omni/physx/bindings/_physx.pyi"


def write(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(doc, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def official_active():
    """Only liveness; never opens official result files."""
    lock = EVAL / "evaluation.lock"
    if lock.exists():
        with lock.open("rb") as f:
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            args = (proc / "cmdline").read_bytes().split(b"\0")
        except (FileNotFoundError, ProcessLookupError):
            continue
        if str(EVAL / "evaluate.py").encode() in args and (b"run" in args or b"task" in args):
            return True
        if any(a.startswith(b"eval-round3-") for a in args):
            return True
        if b"vla_lab/scripts/eval_smolvla.py" in args and any(str(EVAL).encode() in a for a in args):
            return True
    return False


def science_gate(active=official_active, evaluator=None):
    need(not active(), "R5 official runtime active; do not read its outcomes")
    if evaluator is None:
        need(sha(EVAL/"evaluate.py") == "ff201701b49867e520bbe97af5eadaaedb0c9011ab68393ec1d3dab288667bd1",
             "unrecognized R5 evaluation verifier")
        sys.path.insert(0, str(EVAL))
        evaluator = module(EVAL / "evaluate.py", "pilot_r5_evaluation_gate")
    result = evaluator.audit_result()
    need(result["status"] == "scientific" and result["phase"] in ("development", "confirmation")
         and result["complete_evidence"] is False, "only independently audited R5 scientific rejection permits pilot")
    need(not active(), "R5 evaluation resumed during independent audit")
    return {"phase": result["phase"], "terminal": result["path"], "terminal_sha256": result["terminal_sha256"]}


def binding():
    need(all(sha(DIAG / p) == h for p, h in PINNED.items()), "static exact TRAIN evidence changed")
    need(sha(evidence.GEOM) == load(DIAG/"inputs.json")["source"]["geometry_proxy_source_sha256"],
         "actual geometry code differs from static proof")
    need(sha(EVAL/"evaluate.py") == "ff201701b49867e520bbe97af5eadaaedb0c9011ab68393ec1d3dab288667bd1",
         "original R5 evaluator source changed")
    need(sha(OLD_CALIBRATED) == "109531e0891e009ff07209aa453b8d6608c98e154caeb391da240ffc00c0a570",
         "historical calibration or original pose controller changed")
    witness = admission.exact_evidence()
    m = load(PARENT / "manifest.json")
    need(m["task"] == "T4" and m["seed"] == guards.SEED and m["split"] == "train"
         and m["success_original"] is False and m["policy"]["sha256"] == R4
         and m["horizon"] == guards.HORIZON and m["n_action_steps"] == 50,
         "not the exact R4 TRAIN4037 parent")
    stub = PHYSX_STUB.read_text()
    need(all(x in stub for x in ("def collider0(", "def collider1(", "def actor0(", "def actor1(",
                                "def impulse(", "def subscribe_contact_report_events(")),
         "pinned runtime lacks body/collider/impulse reporting API; pilot disabled")
    files = [Path(__file__), HERE / "guards.py", HERE / "test_pilot.py", HERE / "run.bash", BASE,
             OLD_CALIBRATED, EVAL / "evaluate.py", PHYSX_STUB, evidence.GEOM,
             E / "followup/code/qualify_repair.py", E / "next-round/code/round2_repair.py",
             E / "runstage.bash", E / "round-03-repairs/repair-index.json",
             E / "round-03-repairs/audits/T4-4037.json", PARENT / "manifest.json", PARENT / "execution.npz",
             E / "code/train-lib/iter_recap_fixture_repair.py", P / "vla_lab/scripts/oracle.py",
             P / "scripts/kinematics.py", P / "vla_lab/scripts/build_recap_mixed.py",
             P / "vla_lab/scripts/meter_human_study.py", P / "run_python.sh"]
    sources = {str((DIAG / name).resolve()): digest for name, digest in PINNED.items()}
    prior_contract = E/"round-03-repairs/repair-contract.json"
    old_sources = load(prior_contract)["source_sha256"]
    need(all(sha(Path(path)) == digest for path, digest in old_sources.items()), "original physical replay sources changed")
    sources.update(old_sources)
    sources[str(prior_contract)] = sha(prior_contract)
    sources.update({str(p.resolve()): sha(p) for p in files})
    for name, digest in m["sources_sha256"].items():
        need(sha(P / name) == digest, "actual parent runtime source drift")
        sources[str((P / name).resolve())] = digest
    sources[str(P / "environments/T04.usd")] = m["scene_sha256"]
    need(sha(P / "environments/T04.usd") == m["scene_sha256"], "scene changed")
    return witness, m, {"kind": "r4-t4-4037-grid200-distinct-pilot-v1", "task": "T4", "seed": guards.SEED,
        "cut": guards.CUT, "horizon": guards.HORIZON, "parent": str(PARENT), "output": str(OUTPUT),
        "max_trials": 1, "sources": sources, "exact_prefix_required": True, "no_reset_after_takeover": True,
        "evaluation_use": False, "automatic_ingestion_or_training": False,
        "unchanged_old_4030_calibration": True, "same_pose_degrees": [40, 40],
        "offset_m": [-.020, -.010, .010], "measured_independent_finger_range_m": [.040, .045],
        "source_policy_sha256": R4, "raw_parent_provenance": witness[-1],
        "runtime_map_required": {"scene_body": guards.SCENE_BODY, "handle": guards.HANDLE,
                                 "finger_actors": list(guards.FINGER_ACTORS),
                                 "finger_colliders": list(guards.FINGER_COLLIDERS)},
        "guard_scope": "full nonzero contact reports plus left-hand/drawer measured and proposed discrete-pose convex proxy; not continuous full-scene clearance"}


def read_registration():
    witness, m, expected = binding()
    reg = load(REG)
    need(reg == dict(expected, registered_unix_ns=reg["registered_unix_ns"], scientific_gate=reg["scientific_gate"]),
         "prospective pilot contract drift")
    return witness, m, reg


def register():
    gate = science_gate()  # Never even creates a contract while actual R5 is live.
    need(not any(p.exists() for p in (REG, STARTED, OUTPUT, AUDIT)), "single trial already declared or consumed")
    _, _, doc = binding()
    write(REG, dict(doc, registered_unix_ns=time.time_ns(), scientific_gate=gate))


def expected_command():
    return ["sim", "./run_python.sh", str(Path(__file__)), "run", "--parent", str(PARENT), "--output", str(OUTPUT)]


def require_meter():
    need(COMMAND.is_file() and shlex.split(COMMAND.read_text()) == expected_command() and not METER.exists(),
         "not a fresh exact metered command")
    ancestors, stage_pids = [], []
    pid = os.getppid()
    while pid > 1:
        proc = Path("/proc") / str(pid)
        args = (proc / "cmdline").read_bytes().split(b"\0")
        ancestors.append(args)
        if str(E / "runstage.bash").encode() in args and LABEL.encode() in args:
            stage_pids.append(pid)
        pid = int(next(s.split()[1] for s in (proc / "status").read_text().splitlines() if s.startswith("PPid:")))
    need(stage_pids and any(b"vla_lab/scripts/meter_human_study.py" in a
         and str(E / "logs" / LABEL).encode() in a for a in ancestors), "no live stage/meter ancestry")
    lock = W / "human-correction-study/locks/simulator.lock"
    need(any((Path("/proc") / str(pid) / "fd/8").resolve() == lock.resolve() for pid in stage_pids),
         "no inherited simulator-lock descriptor")


class Runtime:
    def __init__(self, env, witness):
        # Called only inside the guarded physical collector, never by CPU preparation.
        from pxr import UsdPhysics, PhysicsSchemaTools
        from omni.physx import get_physx_simulation_interface
        import rby1_format as R
        self.env, self.witness, self.R = env, witness, R
        self.states, self.actions, self.targets, self.frames = [], [], [], []
        self.after = []
        self.contacts, self.callback_error, self.admitted, self.teacher = [], None, False, None
        self.allow_handle, self.abort, self.proof = False, None, None
        self.initial = witness[4][-1]["progress"]
        self.g = evidence.load_geometry().Geometry()
        need(env.seed == guards.SEED and env.task == "T4", "runtime scene/seed mismatch")
        guards.measured_fingers(env)
        for body in (guards.SCENE_BODY, *guards.FINGER_ACTORS):
            prim = env.stage.GetPrimAtPath(body)
            need(prim.IsValid() and prim.HasAPI(UsdPhysics.RigidBodyAPI), "unverified runtime rigid-body mapping")
        for collider in (guards.HANDLE, *guards.FINGER_COLLIDERS):
            prim = env.stage.GetPrimAtPath(collider)
            need(prim.IsValid() and prim.HasAPI(UsdPhysics.CollisionAPI), "unverified runtime collider mapping")
        all_scene = {str(p.GetPath()) for p in env.stage.Traverse()
                     if str(p.GetPath()).startswith(guards.SCENE_BODY + "/Collisions/")
                     and p.HasAPI(UsdPhysics.CollisionAPI)}
        need({name for name, _ in self.g.raw} == {Path(p).name for p in all_scene},
             "static/runtime drawer collider map differs")

        def callback(headers, data):
            try:
                self.contacts.extend(guards.contact_rows(headers, data, PhysicsSchemaTools.intToSdfPath))
            except Exception as exc:
                self.callback_error = repr(exc)  # Native callback exceptions must fail closed.

        self.subscription = get_physx_simulation_interface().subscribe_contact_report_events(callback)
        need(self.subscription is not None, "contact reporting subscription unavailable")
        self.original_apply, self.original_action = env.apply, env.action
        env.apply, env.action = self.apply, self.action
        env._r4_t4_pilot = self

    def hits(self, q, travel):
        q = np.asarray(q)
        need(q.shape == (18,) and np.isfinite(q).all(), "invalid runtime q for clearance")
        actual = self.g.r.q_from_dict(dict(zip(self.env.names, q, strict=True)))
        self.g.obstacles(travel)
        return self.g.hits(actual, inf=.002)

    def check_current(self, allow_handle):
        env = self.env
        if self.abort:
            return self.abort
        try:
            reason = guards.safety_reason(initial=self.initial, travel=env.drawer_travel("Drawer001"),
                measured=guards.measured_fingers(env), contacts=self.contacts,
                hits=self.hits(env.get_q(), env.drawer_travel("Drawer001")), allow_handle=allow_handle,
                callback_error=self.callback_error)
        except Exception as exc:
            reason = "runtime_measurement_or_geometry_unverified:" + repr(exc)
        if reason:
            self.abort = reason
        return reason

    def observe(self, row, context):
        t = len(self.frames)
        q = self.env.get_q()
        state = self.R.state16(q[None], self.env.names)[0]
        self.states.append(state.copy())
        measured = guards.measured_fingers(self.env)
        frame = {"t": t, "measured_q18": q.tolist(), "measured_fingers": measured,
                 "raw_contacts_from_prior_control": list(self.contacts), "callback_error": self.callback_error,
                 "abort": self.abort, "allow_handle": self.allow_handle}
        self.frames.append(frame)
        return frame

    def action(self, q, goals):
        previous_target = self.env.target.copy()
        result = self.original_action(q, goals)
        reason = self.check_current(self.allow_handle)
        if not reason:
            try:
                if guards.geometry_veto(self.hits(result, self.env.drawer_travel("Drawer001")), self.allow_handle):
                    reason = "proposed_command_clearance_veto"
            except Exception as exc:
                reason = "proposed_command_clearance_unverified:" + repr(exc)
        if reason:
            self.abort = reason
            self.env.grip_open["left"] = True
            # original_action already slewed fingers once; restore before the
            # guarded replacement so open-hold cannot double the finger speed.
            self.env.target[:] = previous_target
            for side in ("left", "right"):
                self.env.target[self.env.arms[side]] = q[self.env.arms[side]]
            self.env.finger_step()
            result = self.env.target.copy()
            if self.teacher:
                self.teacher.notes["command_hold"] = {"reason": reason, "time": float(self.env.time)}
                self.teacher.stage = "r4_t4_4037_open_hold:" + reason
        self.frames[-1]["command_guard"] = {"abort": self.abort, "allow_handle": self.allow_handle}
        return result

    def apply(self, target):
        # This exact array is also what the immutable base collector records.
        arm_idx, _ = self.R._idx(self.env.names)
        action = np.r_[target[arm_idx], float(self.env.grip_open["right"]),
                       float(self.env.grip_open["left"])].astype(np.float32)
        self.actions.append(action.copy()); self.targets.append(target.copy())
        self.contacts.clear()
        self.original_apply(target)
        if self.admitted:
            reason = self.check_current(self.allow_handle)
            self.after.append({"t": len(self.actions)-1, "measured_q18": self.env.get_q().tolist(),
                "travel": float(self.env.drawer_travel("Drawer001")), "allow_handle": self.allow_handle,
                "contacts": list(self.contacts), "callback_error": self.callback_error, "abort": reason})


def run(parent, output):
    gate = science_gate()
    witness, pm, reg = read_registration()
    need(parent == PARENT and output == OUTPUT and gate == reg["scientific_gate"]
         and not OUTPUT.exists() and not STARTED.exists(), "wrong source/output or consumed single trial")
    require_meter()
    write(STARTED, dict(registration_sha256=sha(REG), command_sha256=sha(COMMAND),
                       started_unix_ns=time.time_ns(), scientific_gate=gate))
    base = module(BASE, "distinct_t4_4037_base_collector")
    observe = base.observe_target
    runtime = None
    raw_history, raw_contexts = [], []

    def observed(env, history):
        nonlocal runtime
        row, ctx = observe(env, history)
        if runtime is None:
            runtime = Runtime(env, witness)
        frame = runtime.observe(row, ctx)
        raw_history.append(row); raw_contexts.append(dict(ctx))
        if len(raw_history) <= guards.CUT + 1:
            t = len(raw_history)-1
            need(np.array_equal(np.asarray(runtime.states), witness[0][:t+1])
                 and np.array_equal(np.asarray(raw_history), witness[3][:t+1])
                 and raw_contexts == witness[4][:t+1], "exact pre-state/physical history diverged; no alternative pose")
            if t == guards.CUT:
                out, why = admission.decision(witness, t=t, states16=np.asarray(runtime.states),
                    applied_actions16=np.asarray(runtime.actions), simulator_targets=np.asarray(runtime.targets),
                    observations=np.asarray(raw_history), drawer_context=raw_contexts,
                    measured_joint_positions=frame["measured_fingers"])
                need(out is not None and why is None, "live admission refused: " + str(why))
                need(runtime.check_current(False) is None, "entry contact/clearance refused")
                runtime.proof = {"rule": "exact_r4_t4_4037_native200_v1", "task": "T4", "seed": guards.SEED,
                    "action_index": guards.CUT, "progress": ctx["progress"], "remaining_actions": guards.HORIZON-guards.CUT,
                    "measured_fingers": frame["measured_fingers"], "exact_parent_execution_sha256": sha(PARENT/"execution.npz")}
                runtime.admitted = True
        return row, dict(ctx, pilot_measured_fingers=frame["measured_fingers"])

    def failure(history, contexts, task):
        return runtime.proof if task == "T4" and len(history) == guards.CUT+1 and runtime.admitted else None

    base.validate_parent = lambda source: pm if source.resolve() == PARENT else (_ for _ in ()).throw(ValueError("wrong parent"))
    base.observe_target, base.failure_evidence, base.recovery_plan = observed, failure, guards.recovery_plan
    sys.argv = [str(BASE), "--parent", str(PARENT), "--output", str(OUTPUT)]
    try:
        base.main()
        need(runtime is not None and runtime.admitted and (CHILD/"manifest.json").is_file(), "no physical completion")
        write(CHILD/"pilot-measurements.json", {"kind": "exact-r4-t4-4037-live-safety-v1",
            "pilot_contract_sha256": sha(REG), "frames": runtime.frames, "aborted": runtime.abort,
            "after_controls": runtime.after,
            "terminal_contacts": runtime.contacts, "callback_error": runtime.callback_error,
            "actual_applied_targets": np.asarray(runtime.targets).tolist(), "actual_actions16": np.asarray(runtime.actions).tolist()})
    finally:
        if runtime is not None:
            runtime.subscription = None


def audit():
    witness, pm, reg = read_registration()
    from round2_repair import check_outcome
    from qualify_repair import verify_arrays, SHAPES
    from collect_recap_rollouts import validate_saved_dataset, validate_observation
    started, usage = load(STARTED), load(METER)
    meter_start_ns = int(datetime.fromisoformat(usage["started"]).timestamp()*1e9)
    need(usage["exit_code"] == 0 and usage["error"] is None and usage["samples"] > 0
         and usage["device_peak_mib"] <= 15000 and usage["command"] == expected_command()[1:]
         and shlex.split(COMMAND.read_text()) == expected_command()
         and started["registration_sha256"] == sha(REG) and started["command_sha256"] == sha(COMMAND)
         and started["scientific_gate"] == reg["scientific_gate"]
         and reg["registered_unix_ns"] <= meter_start_ns <= started["started_unix_ns"] <= METER.stat().st_mtime_ns,
         "invalid completed metered pilot")
    m, telemetry = load(CHILD/"manifest.json"), load(CHILD/"pilot-measurements.json")
    check_outcome(m, "T4", guards.SEED, m["success_original"], pm["policy"])
    need(m["collector_sha256"] == sha(BASE) and m["prefix_actions"] == guards.CUT
         and m["parent"] == str(PARENT) and m["parent_manifest_sha256"] == sha(PARENT/"manifest.json")
         and m["parent_execution_sha256"] == sha(PARENT/"execution.npz") and m["no_reset_after_takeover"] is True
         and telemetry["pilot_contract_sha256"] == sha(REG)
         and (CHILD/"manifest.json").stat().st_mtime_ns >= started["started_unix_ns"] >= reg["registered_unix_ns"]
         and not (CHILD/"error.json").exists(), "unbound physical child")
    for key in ("scene_sha256", "sources_sha256", "joint_names", "action_names", "instruction", "camera_keys",
                "physics_dt", "self_collision"):
        need(m[key] == pm[key], "changed scene or control contract: " + key)
    frames = telemetry["frames"]
    with np.load(CHILD/"execution.npz", allow_pickle=False) as x, np.load(PARENT/"execution.npz", allow_pickle=False) as y:
        need(len(frames) == len(x["actions"]) and np.array_equal(x["actions"], np.asarray(telemetry["actual_actions16"], np.float32))
             and np.array_equal(x["simulator_targets"], np.asarray(telemetry["actual_applied_targets"])), "unmatched applied command telemetry")
        contexts = [json.loads(v) for v in x["fixture_context"]]
        base_keys = set(witness[4][0])
        stripped = [{k: c[k] for k in base_keys} for c in contexts]
        measured = frames[guards.CUT]["measured_fingers"]
        out, why = admission.decision(witness, t=guards.CUT, states16=x["states"][:guards.CUT+1],
            applied_actions16=x["actions"][:guards.CUT], simulator_targets=x["simulator_targets"][:guards.CUT],
            observations=x["diagnostics"][:guards.CUT+1], drawer_context=stripped[:guards.CUT+1],
            measured_joint_positions=measured)
        need(out is not None and why is None, "exact live pre-state admission not reproduced")
        proof = {"rule": "exact_r4_t4_4037_native200_v1", "task": "T4", "seed": guards.SEED,
                 "action_index": guards.CUT, "progress": stripped[guards.CUT]["progress"],
                 "remaining_actions": guards.HORIZON-guards.CUT, "measured_fingers": measured,
                 "exact_parent_execution_sha256": sha(PARENT/"execution.npz")}
        result = verify_arrays(m, pm, x, y, lambda data, task, stop: (guards.CUT, proof))
        need(result["error"] == 0., "prefix state not bit-exact")
        validate_saved_dataset(CHILD/"dataset", x["states"], x["actions"], SHAPES)
        for t, frame in enumerate(frames):
            q = np.asarray(frame["measured_q18"])
            import rby1_format as R
            expected = {j: float(q[pm["joint_names"].index(j)]) for j in guards.FINGER_JOINTS}
            need(frame["t"] == t and frame["measured_fingers"] == expected
                 and contexts[t]["pilot_measured_fingers"] == expected
                 and np.array_equal(R.state16(q[None], pm["joint_names"])[0], x["states"][t]),
                 "measured joint/camera-row mismatch")
        need([s["t"] for s in telemetry["after_controls"]] == list(range(guards.CUT, len(frames))),
             "missing actual post-control force/clearance samples")
        if m["success_original"] and telemetry["aborted"] is None:
            g = evidence.load_geometry().Geometry()
            for sample in telemetry["after_controls"]:
                q = np.asarray(sample["measured_q18"])
                measured = {j: float(q[pm["joint_names"].index(j)]) for j in guards.FINGER_JOINTS}
                g.obstacles(sample["travel"])
                hits = g.hits(g.r.q_from_dict(dict(zip(pm["joint_names"], q, strict=True))), inf=.002)
                reason = guards.safety_reason(initial=witness[4][-1]["progress"], travel=sample["travel"],
                    measured=measured, contacts=sample["contacts"], hits=hits,
                    allow_handle=sample["allow_handle"], callback_error=sample["callback_error"])
                need(reason is None and sample["abort"] is None, "successful child violates physical safety evidence")
    with np.load(CHILD/"terminal_observation.npz", allow_pickle=False) as z:
        validate_observation(z["state"], z, SHAPES)
    admitted_success = bool(m["success_original"] and telemetry["aborted"] is None and telemetry["callback_error"] is None
                             and not any(f["abort"] or f.get("command_guard", {}).get("abort") for f in frames))
    write(AUDIT, {"kind": "r4-t4-4037-post-rejection-single-physical-audit-v1", "task": "T4", "seed": guards.SEED,
        "original_success": m["success_original"], "guarded_physical_success": admitted_success,
        "actor_positive_eligible": admitted_success, "evaluation_use": False, "automatic_ingestion": False,
        "parent": str(PARENT), "child": str(CHILD), "pilot_contract_sha256": sha(REG), "meter_sha256": sha(METER),
        "files_sha256": {str(p.relative_to(CHILD)): sha(p) for p in sorted(CHILD.rglob("*")) if p.is_file()}, **result})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("check-inputs", "register", "verify", "run", "audit"))
    p.add_argument("--parent", type=Path); p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.op == "check-inputs":
        binding(); print("INPUTS_ONLY: no outcome read, no registration, no simulator, no success claim")
    elif a.op == "register":
        register(); print("REGISTERED", sha(REG))
    elif a.op == "verify":
        read_registration(); print("VERIFIED", sha(REG))
    elif a.op == "run":
        run(a.parent, a.output)
    else:
        audit()


if __name__ == "__main__":
    main()
